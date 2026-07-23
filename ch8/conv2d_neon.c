// （1）C语言部分（NEON优化卷积）
#include <arm_neon.h>
#include <stdint.h>
#include <stdlib.h>

// NEON优化的卷积函数
void conv2d_neon(float* input, float* kernel, float* output, int input_size, int kernel_size, int output_size) {
    int pad = kernel_size / 2;
    for (int i = 0; i < output_size; i++) {
        for (int j = 0; j < output_size; j++) {
            float32x4_t sum = vmovq_n_f32(0.0); // 初始化NEON寄存器为0
            for (int ki = 0; ki < kernel_size; ki++) {
                for (int kj = 0; kj < kernel_size; kj += 4) {
                    // 加载输入数据和卷积核数据到NEON寄存器
                    float32x4_t input_vec = vld1q_f32(&input[(i + ki) * input_size + (j + kj)]);
                    float32x4_t kernel_vec = vld1q_f32(&kernel[ki * kernel_size + kj]);
                    // 乘加操作
                    sum = vmlaq_f32(sum, input_vec, kernel_vec);
                }
            }
            // 将NEON寄存器中的结果累加并存储到输出
            output[i * output_size + j] = vaddvq_f32(sum);
        }
    }
}


gcc -shared -o libconv2d_neon.so -fPIC conv2d_neon.c
