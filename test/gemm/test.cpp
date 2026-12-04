#include <rocm_sgemm/kernel_loader.hpp>
#include <test.hpp>

inline rocm_sgemm::loader& sgemm_loader()
{
    static rocm_sgemm::loader instance;
    return instance;
}

template<m_layout layout_A, m_layout layout_B, m_layout layout_C>
struct LayoutWrapper
{
    static constexpr m_layout a_layout = layout_A;
    static constexpr m_layout b_layout = layout_B;
    static constexpr m_layout c_layout = layout_C;
};

using OrderColColCol = LayoutWrapper<m_layout::col_major, m_layout::col_major, m_layout::col_major>;
using OrderRowColCol = LayoutWrapper<m_layout::row_major, m_layout::col_major, m_layout::col_major>;
using OrderColRowCol = LayoutWrapper<m_layout::col_major, m_layout::row_major, m_layout::col_major>;
using OrderRowRowCol = LayoutWrapper<m_layout::row_major, m_layout::row_major, m_layout::col_major>;
using OrderColColRow = LayoutWrapper<m_layout::col_major, m_layout::col_major, m_layout::row_major>;
using OrderRowColRow = LayoutWrapper<m_layout::row_major, m_layout::col_major, m_layout::row_major>;
using OrderColRowRow = LayoutWrapper<m_layout::col_major, m_layout::row_major, m_layout::row_major>;
using OrderRowRowRow = LayoutWrapper<m_layout::row_major, m_layout::row_major, m_layout::row_major>;

template<class LayoutT>
class GEMMTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        HIP_CHECK(hipStreamCreate(&stream));
    }

    void TearDown() override
    {
        HIP_CHECK(hipStreamDestroy(stream));
    }

    // Template function to run matrix multiplication and verify results
    void VerifyGEMM(size_t M, size_t N, size_t K)
    {
        // Allocate memory on host
        matrix<float, LayoutT::a_layout> h_A(M, K);
        matrix<float, LayoutT::b_layout> h_B(K, N);
        matrix<float, LayoutT::c_layout> h_C(M, N);
        matrix<float, LayoutT::c_layout> h_C_ref(M, N);

        // Initialize input matrices with random values
        init_matrix(h_A);
        init_matrix(h_B);

        // Allocate memory on device
        float *d_A, *d_B, *d_C;
        HIP_CHECK(hipMalloc(&d_A, h_A.size() * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_B, h_B.size() * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_C, h_C.size() * sizeof(float)));

        // Copy data from host to device
        HIP_CHECK(hipMemcpy(d_A, h_A.data(), h_A.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_B, h_B.data(), h_B.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipDeviceSynchronize());

        // Execute the matrix multiplication on GPU
        sgemm_loader()
            .gemm<static_cast<rocm_sgemm::m_layout>(LayoutT::c_layout),
                  static_cast<rocm_sgemm::m_layout>(LayoutT::a_layout),
                  static_cast<rocm_sgemm::m_layout>(LayoutT::b_layout)>(d_C,
                                                                        d_A,
                                                                        d_B,
                                                                        M,
                                                                        N,
                                                                        K,
                                                                        stream);
        HIP_CHECK(hipPeekAtLastError());
        HIP_CHECK(hipDeviceSynchronize());

        // Copy the result back to host
        HIP_CHECK(hipMemcpy(h_C.data(), d_C, M * N * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipDeviceSynchronize());

        // Calculate reference result on CPU
        sgemm_cpu(h_C_ref, h_A, h_B);

        // Verify results using Google Test assertions
        ASSERT_EQ(h_C.size(), h_C_ref.size()) << "Result size mismatch";

        constexpr float tolerance = 1e-4f;
        for(size_t i = 0; i < M; ++i)
        {
            for(size_t j = 0; j < N; ++j)
            {
                ASSERT_NEAR(h_C(i, j), h_C_ref(i, j), tolerance)
                    << "Mismatch at (" << i << "," << j << ")";
            }
        }

        // Free device memory
        HIP_CHECK(hipFree(d_A));
        HIP_CHECK(hipFree(d_B));
        HIP_CHECK(hipFree(d_C));
    }

private:
    hipStream_t stream;
};

using LayoutTypes = ::testing::Types<OrderColColCol,
                                     OrderRowColCol,
                                     OrderColRowCol,
                                     OrderRowRowCol,
                                     OrderColColRow,
                                     OrderRowColRow,
                                     OrderColRowRow,
                                     OrderRowRowRow>;

TYPED_TEST_SUITE(GEMMTest, LayoutTypes);

TYPED_TEST(GEMMTest, Size128x128x128)
{
    this->VerifyGEMM(128, 128, 128);
}

TYPED_TEST(GEMMTest, Size128x256x128)
{
    this->VerifyGEMM(128, 256, 128);
}

TYPED_TEST(GEMMTest, Size128x128x256)
{
    this->VerifyGEMM(128, 128, 256);
}

TYPED_TEST(GEMMTest, Size256x128x128)
{
    this->VerifyGEMM(256, 128, 128);
}

TYPED_TEST(GEMMTest, Size256x256x256)
{
    this->VerifyGEMM(256, 256, 256);
}

TYPED_TEST(GEMMTest, Size320x320x320)
{
    this->VerifyGEMM(320, 320, 320);
}

TYPED_TEST(GEMMTest, Size320x512x512)
{
    this->VerifyGEMM(320, 512, 512);
}

TYPED_TEST(GEMMTest, Size512x320x320)
{
    this->VerifyGEMM(512, 320, 320);
}

TYPED_TEST(GEMMTest, Size512x512x320)
{
    this->VerifyGEMM(512, 512, 320);
}

TYPED_TEST(GEMMTest, Size512x320x512)
{
    this->VerifyGEMM(512, 320, 512);
}

TYPED_TEST(GEMMTest, Size512x512x512)
{
    this->VerifyGEMM(512, 512, 512);
}

TYPED_TEST(GEMMTest, Size1024x256x256)
{
    this->VerifyGEMM(1024, 256, 256);
}

TYPED_TEST(GEMMTest, Size256x1024x256)
{
    this->VerifyGEMM(256, 1024, 256);
}

// Sizes that are no multiple of any tile or vector: ragged edges in every mode, matrices smaller
// than a tile, and K below one K step.
TYPED_TEST(GEMMTest, Size1x1x1)
{
    this->VerifyGEMM(1, 1, 1);
}

TYPED_TEST(GEMMTest, Size17x33x65)
{
    this->VerifyGEMM(17, 33, 65);
}

TYPED_TEST(GEMMTest, Size127x129x31)
{
    this->VerifyGEMM(127, 129, 31);
}

TYPED_TEST(GEMMTest, Size333x197x77)
{
    this->VerifyGEMM(333, 197, 77);
}

TYPED_TEST(GEMMTest, Size64x64x8)
{
    this->VerifyGEMM(64, 64, 8);
}

TYPED_TEST(GEMMTest, Size513x255x129)
{
    this->VerifyGEMM(513, 255, 129);
}

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
