#include "mxfp8_f16_gemm.cuh"

#include "common.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__has_include)
#if __has_include(<cutlass/cutlass.h>)
#define GGML_MX16_HAVE_CUTLASS 1
#endif
#endif
#ifndef GGML_MX16_HAVE_CUTLASS
#define GGML_MX16_HAVE_CUTLASS 0
#endif

#if GGML_MX16_HAVE_CUTLASS

#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/gemm/device/gemm_universal.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/threadblock/threadblock_swizzle.h"
#include "cutlass/gemm/threadblock/threadblock_swizzle_streamk.h"
#include "cutlass/gemm/warp/default_mma_tensor_op.h"
#include "cutlass/gemm/warp/mma_tensor_op_policy.h"
#include "cutlass/gemm/threadblock/default_mma_core_sm80.h"

// Promoted accumulation: each m16n8k16 F16xweight MMA is evaluated in FP16
// tensor-core accumulation and immediately promoted into a persistent FP32
// accumulator.  This keeps the 2x FP16-accumulate tensor-core throughput while
// removing the long FP16 accumulation chain that caused tail-KLD drift.
namespace cutlass {
namespace arch {
struct OpHalfPromote {};
} // namespace arch

namespace gemm {
namespace warp {

template <typename Shape_>
struct HalfPromoteProxyMma {
    using Shape = Shape_;
    using Operator = cutlass::arch::OpMultiplyAdd;
    using ArchTag = cutlass::arch::Sm80;
    using ElementC = float;
    using LayoutC = cutlass::layout::RowMajor;
    using FragmentC = cutlass::Array<float, 4>;
};

template <
    typename Shape_, typename ElementA_, typename LayoutA_,
    typename ElementB_, typename LayoutB_, typename ElementC_, typename LayoutC_,
    typename Policy_, typename HalfPolicy_, int PartitionsK_ = 1,
    bool AccumulatorsInRowMajor = false>
class MmaTensorOpHalfPromote {
public:
    using Shape = Shape_;
    using ElementA = ElementA_;
    using LayoutA = LayoutA_;
    using ElementB = ElementB_;
    using LayoutB = LayoutB_;
    using ElementC = ElementC_;
    using LayoutC = LayoutC_;
    using Policy = Policy_;

    using HalfOp = cutlass::gemm::warp::MmaTensorOp<
        Shape_, ElementA_, LayoutA_, ElementB_, LayoutB_,
        cutlass::half_t, LayoutC_, HalfPolicy_, PartitionsK_, AccumulatorsInRowMajor>;

    using ArchMmaOperator = typename HalfOp::ArchMmaOperator;
    using MathOperator = typename HalfOp::MathOperator;
    using ArchTag = typename HalfOp::ArchTag;
    using OperatorClass = typename HalfOp::OperatorClass;
    using InstructionShape = typename HalfOp::InstructionShape;

    static ComplexTransform const kTransformA = HalfOp::kTransformA;
    static ComplexTransform const kTransformB = HalfOp::kTransformB;
    static int const kThreadCount = 32;
    static int const kPartitionsK = HalfOp::kPartitionsK;

    using IteratorA = typename HalfOp::IteratorA;
    using FragmentA = typename HalfOp::FragmentA;
    using TransformedFragmentA = typename HalfOp::TransformedFragmentA;

    using IteratorB = typename HalfOp::IteratorB;
    using FragmentB = typename HalfOp::FragmentB;
    using TransformedFragmentB = typename HalfOp::TransformedFragmentB;

    using MmaIterations = typename HalfOp::MmaIterations;
    using FragmentC = cutlass::Array<float, HalfOp::FragmentC::kElements>;
    using IteratorC = cutlass::gemm::warp::MmaTensorOpAccumulatorTileIterator<
        Shape_, ElementC, LayoutC_, InstructionShape, typename Policy_::OpDelta>;

    CUTLASS_DEVICE
    MmaTensorOpHalfPromote() {}

    CUTLASS_DEVICE
    void operator()(
        FragmentC &D,
        TransformedFragmentA const &A,
        TransformedFragmentB const &B,
        FragmentC const &C) const {
        using HalfFragC = typename HalfOp::FragmentC;
        HalfFragC tmp;
        tmp.clear();
        HalfOp half_op;
        half_op(tmp, A, B, tmp);
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < FragmentC::kElements; ++i) {
            D[i] = C[i] + static_cast<float>(tmp[i]);
        }
    }

    CUTLASS_DEVICE
    void transform(
        TransformedFragmentA &dst_A, TransformedFragmentB &dst_B,
        FragmentA const &A, FragmentB const &B) const {
        HalfOp half_op;
        half_op.transform(dst_A, dst_B, A, B);
    }
};

} // namespace warp
} // namespace gemm
} // namespace cutlass

namespace cutlass {
namespace gemm {
namespace threadblock {

// RowMajor activations [M,K] x ColumnMajor weights [K,N] (weights stored as
// N rows of K), matching the layout used by ggml_cuda_mul_mat_cublas_impl.
template <
    typename Shape_, typename WarpShape_, typename InstructionShape_,
    typename LayoutC_, int Stages,
    cutlass::arch::CacheOperation::Kind CacheOpA,
    cutlass::arch::CacheOperation::Kind CacheOpB>
struct DefaultMmaCore<
    Shape_, WarpShape_, InstructionShape_,
    cutlass::half_t, cutlass::layout::RowMajor,
    cutlass::half_t, cutlass::layout::ColumnMajor,
    float, LayoutC_, cutlass::arch::OpClassTensorOp, Stages,
    cutlass::arch::OpHalfPromote, false, CacheOpA, CacheOpB> {
    using Shape = Shape_;
    using WarpShape = WarpShape_;
    using InstructionShape = InstructionShape_;
    using ElementA = cutlass::half_t;
    using LayoutA = cutlass::layout::RowMajor;
    using ElementB = cutlass::half_t;
    using LayoutB = cutlass::layout::ColumnMajor;
    using ElementC = float;
    using LayoutC = LayoutC_;
    static int const kStages = Stages;
    static cutlass::arch::CacheOperation::Kind const kCacheOpA = CacheOpA;
    static cutlass::arch::CacheOperation::Kind const kCacheOpB = CacheOpB;

    using WarpCount = GemmShape<
        Shape::kM / WarpShape::kM,
        Shape::kN / WarpShape::kN,
        Shape::kK / WarpShape::kK>;
    static_assert(!(Shape::kM % WarpShape::kM) && !(Shape::kN % WarpShape::kN),
                  "threadblock tile must be divisible by warp tile");

    static int const kWarpSize = warp::WarpSize<arch::OpClassTensorOp>::value;
    static int const kThreads = WarpCount::kCount * kWarpSize;
    static int const kAccessSizeInBits = 128;
    using Operator = cutlass::arch::OpHalfPromote;

    static int const kWarpThreadArrangementContiguousA =
        Shape::kK / (kAccessSizeInBits / sizeof_bits<ElementA>::value);
    static int const kWarpThreadArrangementStridedA =
        kWarpSize / kWarpThreadArrangementContiguousA;
    static int const kWarpThreadArrangementContiguousB =
        Shape::kK / (kAccessSizeInBits / sizeof_bits<ElementB>::value);
    static int const kWarpThreadArrangementStridedB =
        kWarpSize / kWarpThreadArrangementContiguousB;

    using SmemLayoutA = layout::RowMajorTensorOpMultiplicandCrosswise<
        sizeof_bits<ElementA>::value, Shape::kK>;
    using SmemLayoutB = layout::ColumnMajorTensorOpMultiplicandCrosswise<
        sizeof_bits<ElementB>::value, Shape::kK>;

    using IteratorThreadMapA = transform::PitchLinearWarpRakedThreadMap<
        layout::PitchLinearShape<Shape::kK, Shape::kM>, kThreads,
        layout::PitchLinearShape<kWarpThreadArrangementContiguousA,
                                 kWarpThreadArrangementStridedA>,
        kAccessSizeInBits / sizeof_bits<ElementA>::value>;
    using SmemIteratorA = transform::threadblock::RegularTileAccessIterator<
        MatrixShape<Shape::kM, Shape::kK>, ElementA, SmemLayoutA, 0,
        IteratorThreadMapA>;

    using IteratorThreadMapB = transform::PitchLinearWarpRakedThreadMap<
        layout::PitchLinearShape<Shape::kK, Shape::kN>, kThreads,
        layout::PitchLinearShape<kWarpThreadArrangementContiguousB,
                                 kWarpThreadArrangementStridedB>,
        kAccessSizeInBits / sizeof_bits<ElementB>::value>;
    using SmemIteratorB = transform::threadblock::RegularTileAccessIterator<
        MatrixShape<Shape::kK, Shape::kN>, ElementB, SmemLayoutB, 1,
        IteratorThreadMapB>;

    using HalfPolicy = cutlass::gemm::warp::MmaTensorOpPolicy<
        cutlass::arch::Mma<
            InstructionShape, 32,
            cutlass::half_t, cutlass::layout::RowMajor,
            cutlass::half_t, cutlass::layout::ColumnMajor,
            cutlass::half_t, cutlass::layout::RowMajor,
            cutlass::arch::OpMultiplyAdd>,
        cutlass::MatrixShape<1, 1>>;
    using PromotePolicy = cutlass::gemm::warp::MmaTensorOpPolicy<
        cutlass::gemm::warp::HalfPromoteProxyMma<InstructionShape>,
        cutlass::MatrixShape<1, 1>>;
    using MmaTensorOp = cutlass::gemm::warp::MmaTensorOpHalfPromote<
        WarpShape, ElementA, SmemLayoutA, ElementB, SmemLayoutB,
        ElementC, LayoutC, PromotePolicy, HalfPolicy, WarpCount::kK>;
    using MmaPolicy = MmaPolicy<MmaTensorOp, MatrixShape<0, 0>, MatrixShape<0, 0>, WarpCount::kK>;
};

} // namespace threadblock
} // namespace gemm
} // namespace cutlass

namespace {

using ElementA = cutlass::half_t;
using ElementB = cutlass::half_t;
using ElementC = float;
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutC = cutlass::layout::RowMajor;
using EpilogueOp = cutlass::epilogue::thread::LinearCombination<ElementC, 4, float, ElementC>;

using BElement = cutlass::bfloat16_t;

template <int TM, int TN, int TK, int WM, int WN, int WK, int STAGES>
using GemmBF16Type = cutlass::gemm::device::Gemm<
    BElement, LayoutA, BElement, LayoutB, float, LayoutC, float,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<TM, TN, TK>,
    cutlass::gemm::GemmShape<WM, WN, WK>,
    cutlass::gemm::GemmShape<16, 8, 16>,
    EpilogueOp,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    STAGES, 8, 8, false, cutlass::arch::OpMultiplyAdd>;

template <int TM, int TN, int TK, int WM, int WN, int WK, int STAGES>
using GemmSKBF16Type = cutlass::gemm::device::GemmUniversal<
    BElement, LayoutA, BElement, LayoutB, float, LayoutC, float,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<TM, TN, TK>,
    cutlass::gemm::GemmShape<WM, WN, WK>,
    cutlass::gemm::GemmShape<16, 8, 16>,
    EpilogueOp,
    cutlass::gemm::threadblock::ThreadblockSwizzleStreamK,
    STAGES, 8, 8, cutlass::arch::OpMultiplyAdd>;

template <int TM, int TN, int TK, int WM, int WN, int WK, int STAGES>
using GemmType = cutlass::gemm::device::Gemm<
    ElementA, LayoutA, ElementB, LayoutB, ElementC, LayoutC, float,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<TM, TN, TK>,
    cutlass::gemm::GemmShape<WM, WN, WK>,
    cutlass::gemm::GemmShape<16, 8, 16>,
    EpilogueOp,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    STAGES, 8, 8, false, cutlass::arch::OpHalfPromote>;

template <int TM, int TN, int TK, int WM, int WN, int WK, int STAGES>
using GemmSKType = cutlass::gemm::device::GemmUniversal<
    ElementA, LayoutA, ElementB, LayoutB, ElementC, LayoutC, float,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<TM, TN, TK>,
    cutlass::gemm::GemmShape<WM, WN, WK>,
    cutlass::gemm::GemmShape<16, 8, 16>,
    EpilogueOp,
    cutlass::gemm::threadblock::ThreadblockSwizzleStreamK,
    STAGES, 8, 8, cutlass::arch::OpHalfPromote>;

template <typename G>
static bool run_gemm_sk(
        ggml_backend_cuda_context & ctx, const void * act, const void * weights, void * dst,
        int64_t M, int64_t N, int64_t K, cudaStream_t stream) {
    typename G::Arguments args(
        cutlass::gemm::GemmUniversalMode::kGemm,
        cutlass::gemm::GemmCoord((int) M, (int) N, (int) K), 1,
        typename EpilogueOp::Params(1.0f, 0.0f),
        act, weights, dst, dst,
        (int64_t) M * K, (int64_t) N * K, (int64_t) M * N, (int64_t) M * N,
        (int64_t) K, (int64_t) K, (int64_t) N, (int64_t) N);
    G gemm;
    if (gemm.can_implement(args) != cutlass::Status::kSuccess) {
        return false;
    }
    const size_t ws = gemm.get_workspace_size(args);
    ggml_cuda_pool_alloc<uint8_t> workspace(ctx.pool(), ws > 0 ? ws : 1);
    cutlass::Status st = gemm.initialize(args, ws > 0 ? workspace.get() : nullptr, stream);
    if (st == cutlass::Status::kSuccess) {
        st = gemm.run(stream);
    }
    return st == cutlass::Status::kSuccess;
}

template <typename G>
static bool run_gemm(
        ggml_backend_cuda_context & ctx, const void * act, const void * weights, void * dst,
        int64_t M, int64_t N, int64_t K, cudaStream_t stream) {
    typename G::Arguments args(
        cutlass::gemm::GemmCoord((int) M, (int) N, (int) K),
        cutlass::TensorRef<ElementA const, LayoutA>((const ElementA *) act, (int64_t) K),
        cutlass::TensorRef<ElementB const, LayoutB>((const ElementB *) weights, (int64_t) K),
        cutlass::TensorRef<ElementC const, LayoutC>((const ElementC *) dst, (int64_t) N),
        cutlass::TensorRef<ElementC, LayoutC>((ElementC *) dst, (int64_t) N),
        typename EpilogueOp::Params(1.0f, 0.0f), 1);
    G gemm;
    if (gemm.can_implement(args) != cutlass::Status::kSuccess) {
        return false;
    }
    const size_t ws = gemm.get_workspace_size(args);
    ggml_cuda_pool_alloc<uint8_t> workspace(ctx.pool(), ws > 0 ? ws : 1);
    cutlass::Status st = gemm.initialize(args, ws > 0 ? workspace.get() : nullptr, stream);
    if (st == cutlass::Status::kSuccess) {
        st = gemm.run(stream);
    }
    return st == cutlass::Status::kSuccess;
}

template <typename G>
static bool run_gemm_sk_bf16(
        ggml_backend_cuda_context & ctx, const void * act, const void * weights, void * dst,
        int64_t M, int64_t N, int64_t K, cudaStream_t stream) {
    typename G::Arguments args(
        cutlass::gemm::GemmUniversalMode::kGemm,
        cutlass::gemm::GemmCoord((int) M, (int) N, (int) K), 1,
        typename EpilogueOp::Params(1.0f, 0.0f),
        act, weights, dst, dst,
        (int64_t) M * K, (int64_t) N * K, (int64_t) M * N, (int64_t) M * N,
        (int64_t) K, (int64_t) K, (int64_t) N, (int64_t) N);
    G gemm;
    if (gemm.can_implement(args) != cutlass::Status::kSuccess) {
        return false;
    }
    const size_t ws = gemm.get_workspace_size(args);
    ggml_cuda_pool_alloc<uint8_t> workspace(ctx.pool(), ws > 0 ? ws : 1);
    cutlass::Status st = gemm.initialize(args, ws > 0 ? workspace.get() : nullptr, stream);
    if (st == cutlass::Status::kSuccess) {
        st = gemm.run(stream);
    }
    return st == cutlass::Status::kSuccess;
}

template <typename G>
static bool run_gemm_bf16(
        ggml_backend_cuda_context & ctx, const void * act, const void * weights, void * dst,
        int64_t M, int64_t N, int64_t K, cudaStream_t stream) {
    typename G::Arguments args(
        cutlass::gemm::GemmCoord((int) M, (int) N, (int) K),
        cutlass::TensorRef<BElement const, LayoutA>((const BElement *) act, (int64_t) K),
        cutlass::TensorRef<BElement const, LayoutB>((const BElement *) weights, (int64_t) K),
        cutlass::TensorRef<float const, LayoutC>((const float *) dst, (int64_t) N),
        cutlass::TensorRef<float, LayoutC>((float *) dst, (int64_t) N),
        typename EpilogueOp::Params(1.0f, 0.0f), 1);
    G gemm;
    if (gemm.can_implement(args) != cutlass::Status::kSuccess) {
        return false;
    }
    const size_t ws = gemm.get_workspace_size(args);
    ggml_cuda_pool_alloc<uint8_t> workspace(ctx.pool(), ws > 0 ? ws : 1);
    cutlass::Status st = gemm.initialize(args, ws > 0 ? workspace.get() : nullptr, stream);
    if (st == cutlass::Status::kSuccess) {
        st = gemm.run(stream);
    }
    return st == cutlass::Status::kSuccess;
}

} // namespace

bool ggml_cuda_mxbf16_gemm(
        ggml_backend_cuda_context & ctx, const void * act_bf16, const void * weights_bf16,
        void * dst_f32, int64_t M, int64_t N, int64_t K) {
    if (M <= 0 || N < 128 || (N % 4) != 0 || K < 32 || (K % 16) != 0) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    if (N >= 5120 && K <= 1024) {
        return run_gemm_sk_bf16<GemmSKBF16Type<128, 128, 32, 64, 64, 32, 3>>(ctx, act_bf16, weights_bf16, dst_f32, M, N, K, stream);
    }
    if (N <= 1024 && K >= 2048) {
        return run_gemm_sk_bf16<GemmSKBF16Type<64, 128, 32, 32, 64, 32, 3>>(ctx, act_bf16, weights_bf16, dst_f32, M, N, K, stream);
    }
    if (N <= 512) {
        return run_gemm_sk_bf16<GemmSKBF16Type<64, 128, 32, 32, 64, 32, 3>>(ctx, act_bf16, weights_bf16, dst_f32, M, N, K, stream);
    }
    return run_gemm_bf16<GemmBF16Type<64, 128, 32, 32, 64, 32, 3>>(ctx, act_bf16, weights_bf16, dst_f32, M, N, K, stream);
}

bool ggml_cuda_mxfp8_f16_gemm(
        ggml_backend_cuda_context & ctx, const void * act_f16, const void * weights_f16,
        void * dst_f32, int64_t M, int64_t N, int64_t K) {
    if (M <= 0 || N < 16 || (N % 4) != 0 || K < 32 || (K % 16) != 0) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    // Shape-selected tiles measured on RTX 4090 (SM89).  Each tile still runs
    // the promoted FP16->FP32 mainloop; Stream-K is used where CTAs underfill.
    if (N >= 4096) {
        return run_gemm_sk<GemmSKType<128, 128, 32, 64, 64, 32, 3>>(ctx, act_f16, weights_f16, dst_f32, M, N, K, stream);
    }
    if (N <= 512) {
        if (K <= 1024) {
            return run_gemm<GemmType<64, 64, 64, 32, 32, 64, 3>>(ctx, act_f16, weights_f16, dst_f32, M, N, K, stream);
        }
        return run_gemm_sk<GemmSKType<64, 128, 32, 32, 64, 32, 3>>(ctx, act_f16, weights_f16, dst_f32, M, N, K, stream);
    }
    if (N <= 1024 && K >= 2048) {
        return run_gemm_sk<GemmSKType<64, 128, 32, 32, 64, 32, 3>>(ctx, act_f16, weights_f16, dst_f32, M, N, K, stream);
    }
    if (K >= 4096) {
        return run_gemm_sk<GemmSKType<128, 128, 32, 64, 64, 32, 3>>(ctx, act_f16, weights_f16, dst_f32, M, N, K, stream);
    }
    if (K >= 2048) {
        return run_gemm<GemmType<64, 128, 64, 32, 64, 64, 3>>(ctx, act_f16, weights_f16, dst_f32, M, N, K, stream);
    }
    return run_gemm<GemmType<64, 128, 32, 32, 64, 32, 3>>(ctx, act_f16, weights_f16, dst_f32, M, N, K, stream);
}

#else // !GGML_MX16_HAVE_CUTLASS

bool ggml_cuda_mxbf16_gemm(
        ggml_backend_cuda_context & ctx, const void * act_bf16, const void * weights_bf16,
        void * dst_f32, int64_t M, int64_t N, int64_t K) {
    GGML_UNUSED_VARS(ctx, act_bf16, weights_bf16, dst_f32, M, N, K);
    return false;
}

bool ggml_cuda_mxfp8_f16_gemm(
        ggml_backend_cuda_context & ctx, const void * act_f16, const void * weights_f16,
        void * dst_f32, int64_t M, int64_t N, int64_t K) {
    GGML_UNUSED_VARS(ctx, act_f16, weights_f16, dst_f32, M, N, K);
    return false;
}

#endif // GGML_MX16_HAVE_CUTLASS

bool ggml_cuda_mxfp8_f16_available() {
    return GGML_MX16_HAVE_CUTLASS != 0;
}
