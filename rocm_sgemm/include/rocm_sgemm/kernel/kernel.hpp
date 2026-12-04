/*
 * MIT License
 *
 * Copyright (c) 2024 Adel Johar
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#ifndef ROCM_SGEMM_KERNEL_HPP
#define ROCM_SGEMM_KERNEL_HPP

#include <rmtile/rmtile.hpp>

#include "common.hpp"

namespace rocm_sgemm
{

namespace rti = rmtile;

// Default configuration
template<m_layout LAYOUT_A, m_layout LAYOUT_B>
struct wave_config
{
    static constexpr int min = 8;
    static constexpr int max = 16;
};

/**
 * @brief How a block's threads share its tile of C: warps in a WARPS_M x WARPS_N grid, each
 * covering WTM x WTN sub-tiles, a warp's lanes in a (32 / THREADS_N) x THREADS_N grid within a
 * sub-tile, and each lane a TTM x TTN block of it.
 */
template<int WARPS_N, int WTM, int WTN, int TTM, int TTN, int THREADS_N>
class register_blocking
{
public:
    static constexpr int threads_m = warp_size / THREADS_N;
    static constexpr int sub_m     = TTM * threads_m;
    static constexpr int sub_n     = TTN * THREADS_N;
    static constexpr int warp_m    = WTM * sub_m;
    static constexpr int warp_n    = WTN * sub_n;

    /// Where a thread's first row and column of C are.
    static constexpr int row_of(int thread)
    {
        return (thread / warp_size / WARPS_N) * warp_m + (thread % warp_size / THREADS_N) * TTM;
    }

    static constexpr int col_of(int thread)
    {
        return (thread / warp_size % WARPS_N) * warp_n + (thread % warp_size % THREADS_N) * TTN;
    }
};

/// A thread's A operand at one k: TTM rows of each of its WTM sub-tiles.
template<class BLOCKING, int BLOCK_M, int THREADS, int WTM, int TTM>
class a_values
{
public:
    using extents_type           = rti::extents<int, BLOCK_M, 1>;
    static constexpr int threads = THREADS;
    static constexpr int contig  = rti::axis::row;
    static constexpr int width   = TTM;
    static constexpr int runs    = WTM;

    static constexpr rti::coord<2> position(int thread, int run)
    {
        return rti::coord<2>{BLOCKING::row_of(thread) + run * BLOCKING::sub_m, 0};
    }
};

/// A thread's B operand at one k: TTN columns of each of its WTN sub-tiles.
template<class BLOCKING, int BLOCK_N, int THREADS, int WTN, int TTN>
class b_values
{
public:
    using extents_type           = rti::extents<int, 1, BLOCK_N>;
    static constexpr int threads = THREADS;
    static constexpr int contig  = rti::axis::col;
    static constexpr int width   = TTN;
    static constexpr int runs    = WTN;

    static constexpr rti::coord<2> position(int thread, int run)
    {
        return rti::coord<2>{0, BLOCKING::col_of(thread) + run * BLOCKING::sub_n};
    }
};

/// A thread's results: for each sub-tile (wm, wn), TTM rows of TTN, one value per run in the
/// order (wm, wn, tm, tn). Stored one value at a time, as the original kernel does: a vector
/// store fed straight by the last fold's FMAs lets the compiler sink every FMA to the store and
/// hold all of that fold's operands live at once.
template<class BLOCKING, int BLOCK_M, int BLOCK_N, int THREADS, int WTM, int WTN, int TTM, int TTN>
class c_values
{
public:
    using extents_type           = rti::extents<int, BLOCK_M, BLOCK_N>;
    static constexpr int threads = THREADS;
    static constexpr int contig  = rti::axis::col;
    static constexpr int width   = 1;
    static constexpr int runs    = WTM * WTN * TTM * TTN;

    // Declared rather than proven over every thread and run, which for a large tile is most of
    // the compile time: a thread's results are all inside the block tile, and its offsets
    // between them do not depend on which thread it is.
    static constexpr int  guaranteed  = runs;
    static constexpr bool steps_alike = true;

    static constexpr rti::coord<2> position(int thread, int run)
    {
        const int wm = run / (WTN * TTM * TTN);
        const int wn = run / (TTM * TTN) % WTN;
        const int tm = run / TTN % TTM;
        const int tn = run % TTN;
        return rti::coord<2>{BLOCKING::row_of(thread) + wm * BLOCKING::sub_m + tm,
                             BLOCKING::col_of(thread) + wn * BLOCKING::sub_n + tn};
    }

    /// The run of value (tm, tn) of sub-tile (wm, wn).
    static constexpr int run_of(int wm, int wn, int tm, int tn)
    {
        return ((wm * WTN + wn) * TTM + tm) * TTN + tn;
    }
};

/**
 * @brief GEMM kernel with hierarchical block/warp/thread tiling and multi-buffered LDS.
 *
 * Both operands are staged K-major, so a thread's operand at each k is one contiguous read. A
 * source whose own contiguous mode is K is staged by a tiling that holds rows in pairs; the copy
 * gathers each pair into one store as it transposes. While a K-tile is computed, the next one
 * streams into registers a piece per k, then lands in the other buffer.
 *
 * @tparam warps_m            Number of warps along the M dimension
 * @tparam warps_n            Number of warps along the N dimension
 * @tparam warp_tile_m_count  Sub-tiles per warp in M
 * @tparam warp_tile_n_count  Sub-tiles per warp in N
 * @tparam thread_tile_m      Elements per thread in M
 * @tparam thread_tile_n      Elements per thread in N
 * @tparam threads_n          Threads along N within a warp (threads_m = warp_size / threads_n)
 * @tparam block_k            K-dimension tile size for LDS blocking
 * @tparam single_buffer      1 = single-buffered LDS, 0 = double-buffered
 * @tparam swizzle            Swizzle value for mapping
 * @tparam is_aligned         1 when M and N are whole multiples of the block, so C needs no
 *                            bound test
 */
template<class T,
         m_layout LAYOUT_C,
         m_layout LAYOUT_A,
         m_layout LAYOUT_B,
         int      warps_m,
         int      warps_n,
         int      warp_tile_m_count,
         int      warp_tile_n_count,
         int      thread_tile_m,
         int      thread_tile_n,
         int      threads_n,
         int      block_k,
         int      single_buffer,
         int      swizzle,
         int      is_aligned>
__device__ __forceinline__ void gemm_impl(
    T* __restrict__ C, const T* __restrict__ A, const T* __restrict__ B, int M, int N, int K)
{
    using blocking = register_blocking<warps_n,
                                       warp_tile_m_count,
                                       warp_tile_n_count,
                                       thread_tile_m,
                                       thread_tile_n,
                                       threads_n>;

    constexpr int threads = warps_m * warps_n * warp_size;
    constexpr int block_m = warps_m * blocking::warp_m;
    constexpr int block_n = warps_n * blocking::warp_n;

    // Consecutive K rows of a transposed stage would collide on the commit; padding staggers them.
    constexpr int pad_a = (LAYOUT_A == m_layout::row_major) ? lds_pad : 0;
    constexpr int pad_b = (LAYOUT_B == m_layout::col_major) ? lds_pad : 0;

    using shape_a = rti::extents<int, block_m, block_k>;
    using shape_b = rti::extents<int, block_k, block_n>;
    using lds_a   = rti::layout_padded<shape_a, rti::axis::row, pad_a>;
    using lds_b   = rti::layout_padded<shape_b, rti::axis::col, pad_b>;

    // A source contiguous along K is staged by rows in pairs, which the copy gathers as it
    // transposes into the K-major tile.
    constexpr int contig_a = contig_mode_of(LAYOUT_A);
    constexpr int contig_b = contig_mode_of(LAYOUT_B);
    using scheme_a         = select<contig_a != rti::axis::row, rti::grouped<2>, rti::striped>;
    using scheme_b         = select<contig_b != rti::axis::col, rti::grouped<2>, rti::striped>;
    using tiling_a
        = rti::tile_map<shape_a, threads, rti::along_t<contig_a>, scheme_a, rti::vector_bits<128>>;
    using tiling_b
        = rti::tile_map<shape_b, threads, rti::along_t<contig_b>, scheme_b, rti::vector_bits<128>>;

    using a_map = a_values<blocking, block_m, threads, warp_tile_m_count, thread_tile_m>;
    using b_map = b_values<blocking, block_n, threads, warp_tile_n_count, thread_tile_n>;
    using c_map = c_values<blocking,
                           block_m,
                           block_n,
                           threads,
                           warp_tile_m_count,
                           warp_tile_n_count,
                           thread_tile_m,
                           thread_tile_n>;

    constexpr bool use_single_buffer = (single_buffer != 0);
    struct a_slot : rti::slot<lds_a, T>
    {};
    struct b_slot : rti::slot<lds_b, T>
    {};
    using stage = rti::shared_ring<use_single_buffer ? 1 : 2, a_slot, b_slot>;

    const auto me = rti::this_workgroup<threads>();

    const int           grid_m = (M + block_m - 1) / block_m;
    const int           grid_n = (N + block_n - 1) / block_n;
    const rti::coord<2> block
        = tile_mapper<block_m, block_n, LAYOUT_A, LAYOUT_B, swizzle>::origin_of(
            me.id(),
            rti::coord<2>{grid_m, grid_n});

    // K is walked from the top tile down, so the only partial tile is the first one loaded: its
    // bound check stays out of the steady state, which streams through the interior. Only K is
    // guarded: rows and columns past M and N feed only results that are never stored.
    const int top_k = ((K + block_k - 1) / block_k - 1) * block_k;
    auto      load_a
        = rti::partition(rti::global_tile(A, M, K, matrix_order<LAYOUT_A>{}, rti::guarded<1>),
                         tiling_a{},
                         me,
                         rti::coord<2>{block[0], top_k},
                         rti::coord<2>{0, -block_k});
    auto load_b
        = rti::partition(rti::global_tile(B, K, N, matrix_order<LAYOUT_B>{}, rti::guarded<0>),
                         tiling_b{},
                         me,
                         rti::coord<2>{top_k, block[1]},
                         rti::coord<2>{-block_k, 0});
    auto stream_a = rti::interior(load_a);
    auto stream_b = rti::interior(load_b);

    __shared__ typename stage::storage lds;
    auto                               ring = stage::bind(lds);

    auto stage_a = rti::partition(ring(a_slot{}), tiling_a{}, me);
    auto stage_b = rti::partition(ring(b_slot{}), tiling_b{}, me);
    auto read_a  = rti::partition(ring(a_slot{}), a_map{}, me);
    auto read_b  = rti::partition(ring(b_slot{}), b_map{}, me);

    rti::register_tile<T, tiling_a> regs_a;
    rti::register_tile<T, tiling_b> regs_b;
    rti::register_tile<T, a_map>    a;
    rti::register_tile<T, b_map>    b;
    rti::register_tile<T, c_map>    c;

    // One K-tile: at each k, stage a piece of the next tile if there is one, read this thread's
    // operands, and run the FMA burst under raised wave priority.
    auto fold = [&]<bool prefetch>(rti::constant<prefetch>, auto tile_a, auto tile_b)
    {
        rti::static_for<0, block_k>(
            [&](auto k_tag)
            {
                constexpr int k = decltype(k_tag)::value;
                if constexpr(prefetch)
                {
                    rti::copy(stream_a, regs_a, rti::piece<k, block_k>);
                    rti::copy(stream_b, regs_b, rti::piece<k, block_k>);
                }
                rti::copy(read_a(tile_a, rti::shift<0, k>), a);
                rti::copy(read_b(tile_b, rti::shift<k, 0>), b);

                // FMA burst over all warp-tile sub-tiles under raised wave priority, fully unrolled.
                __builtin_amdgcn_s_setprio(1);
                rti::static_for<0, warp_tile_m_count * warp_tile_n_count>(
                    [&](auto i)
                    {
                        constexpr int wm = decltype(i)::value / warp_tile_n_count;
                        constexpr int wn = decltype(i)::value % warp_tile_n_count;
                        rti::static_for<0, thread_tile_m * thread_tile_n>(
                            [&](auto j)
                            {
                                constexpr int tm  = decltype(j)::value / thread_tile_n;
                                constexpr int tn  = decltype(j)::value % thread_tile_n;
                                constexpr int run = c_map::run_of(wm, wn, tm, tn);
                                c.set(run, 0, c.get(run, 0) + a.get(wm, tm) * b.get(wn, tn));
                            });
                    });
                __builtin_amdgcn_s_setprio(0);
            });
    };

    rti::copy(load_a, regs_a);
    rti::copy(load_b, regs_b);
    rti::wait(load_a);
    rti::wait(load_b);
    rti::copy(regs_a, stage_a(ring(a_slot{})));
    rti::copy(regs_b, stage_b(ring(b_slot{})));
    __syncthreads();

    for(int k_tile = 0; k_tile < K - block_k; k_tile += block_k)
    {
        ++stream_a;
        ++stream_b;
        fold(rti::constant<true>{}, ring(a_slot{}), ring(b_slot{}));
        rti::wait(stream_a);
        rti::wait(stream_b);

        if constexpr(use_single_buffer)
        {
            // The commit overwrites the buffer just read, so the reads retire first.
            __syncthreads();
        }

        rti::copy(regs_a, stage_a(ring.next(a_slot{})));
        rti::copy(regs_b, stage_b(ring.next(b_slot{})));
        ++ring;
        __syncthreads();
    }

    fold(rti::constant<false>{}, ring(a_slot{}), ring(b_slot{}));

    auto out = rti::partition(rti::global_tile(C, M, N, matrix_order<LAYOUT_C>{}, rti::guarded<>),
                              c_map{},
                              me,
                              block);
    if constexpr(is_aligned)
    {
        rti::copy(c, rti::interior(out));
    }
    else
    {
        rti::copy(c, out);
    }
}

/**
 * @brief Functor wrapping the GEMM kernel launch.
 *
 * The __global__ entry point lives on the struct's static run() so launch_bounds is a fixed
 * attribute of a named symbol that instantiation files reference as &kernel_gemm_impl<...>::run.
 */
template<class T,
         m_layout LAYOUT_C,
         m_layout LAYOUT_A,
         m_layout LAYOUT_B,
         int      warps_m,
         int      warps_n,
         int      warp_tile_m_count,
         int      warp_tile_n_count,
         int      thread_tile_m,
         int      thread_tile_n,
         int      threads_n,
         int      block_k,
         int      single_buffer,
         int      swizzle,
         int      is_aligned>
class kernel_gemm_impl
{
public:
    using config = wave_config<LAYOUT_A, LAYOUT_B>;

    __global__ __launch_bounds__(warp_size * warps_m * warps_n) static void run(
        T* __restrict__ C, const T* __restrict__ A, const T* __restrict__ B, int M, int N, int K)
    {
        gemm_impl<T,
                  LAYOUT_C,
                  LAYOUT_A,
                  LAYOUT_B,
                  warps_m,
                  warps_n,
                  warp_tile_m_count,
                  warp_tile_n_count,
                  thread_tile_m,
                  thread_tile_n,
                  threads_n,
                  block_k,
                  single_buffer,
                  swizzle,
                  is_aligned>(C, A, B, M, N, K);
    }
};

} // namespace rocm_sgemm

#endif // ROCM_SGEMM_KERNEL_HPP
