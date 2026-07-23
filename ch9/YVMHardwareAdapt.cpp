// 9.2.2 YVM的硬件适配与优化
g++ -std=c++17 -O2 -pthread YVMHardwareAdapt.cpp -o YVMHardwareAdapt && ./YVMHardwareAdapt


/*************************************************************
 *  File: YVMHardwareAdapt.cpp
 *  
 *  说明：
 *    该示例演示一个简化版的 YVM (Yet another Virtual Machine)，
 *    展示了如何模拟硬件特性探测、解释执行、伪 JIT 编译以及
 *    多线程并行执行等过程。代码行数较多，含有大量注释，用于
 *    教学展示。
 *
 *  编译示例（Linux）：
 *    g++ -std=c++17 -O2 -pthread YVMHardwareAdapt.cpp -o YVMHardwareAdapt
 *    ./YVMHardwareAdapt
 *
 *************************************************************/

#include <iostream>
#include <vector>
#include <thread>
#include <mutex>
#include <atomic>
#include <chrono>
#include <string>
#include <unordered_map>
#include <random>
#include <functional>
#include <condition_variable>
#include <cmath>

/*************************************************************
 *  0. 全局设置/常量
 *************************************************************/
static const int HOT_THRESHOLD = 5;   // 伪 JIT 编译阈值：若同一段字节码被执行超过5次，就触发"JIT"
static const bool ENABLE_VERBOSE = true; // 是否打印详细日志

/*************************************************************
 *  1. 模拟硬件特性探测
 *     在真实项目中，会使用cpuid或类似API检测CPU的扩展指令。
 *     本处仅作演示：随机返回"支持SSE"或"支持AVX"等等。
 *************************************************************/
enum class CPUFeature {
    NONE = 0,
    SSE  = 1,
    AVX  = 2,
    AVX2 = 3,
};

CPUFeature detectCPUFeature() {
    // 这里我们模拟随机选择一种CPU特性
    // 真正场景中可使用__builtin_cpu_supports("sse4.2")等C++内建函数或汇编检查
    static bool inited = false;
    static CPUFeature detected = CPUFeature::NONE;
    if (!inited) {
        inited = true;
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_int_distribution<int> dist(0, 3);
        int choice = dist(gen);
        switch(choice) {
            case 0: detected = CPUFeature::NONE; break;
            case 1: detected = CPUFeature::SSE;  break;
            case 2: detected = CPUFeature::AVX;  break;
            case 3: detected = CPUFeature::AVX2; break;
        }
    }
    return detected;
}

/*************************************************************
 *  2. 定义YVM的指令集(极简示例)
 *     每条指令ID对应一个操作: push, add, mul, print, ...
 *     我们将用一个枚举来表示指令类型
 *************************************************************/
enum class YVMOpcode : int {
    PUSH_INT   = 0, // param: int值 -> 压栈
    ADD        = 1, // 栈顶两元素相加
    MUL        = 2, // 栈顶两元素相乘
    PRINT      = 3, // 栈顶元素弹出并打印
    LOOP_START = 4, // 伪指令：表明循环开始
    LOOP_END   = 5, // 伪指令：表明循环结束
    SLEEP_MS   = 6, // 休眠指定毫秒
    JIT_HINT   = 7, // 提示可执行某些"JIT优化"
    END        = 8  // 结束程序
};

/*************************************************************
 *  3. 定义字节码结构
 *     在真实项目中，字节码可能很复杂，这里仅以vector存储。
 *     对于部分指令(如PUSH_INT或SLEEP_MS)，需要额外的参数。
 *************************************************************/
struct YVMInstruction {
    YVMOpcode opcode;
    int param;  // 对应指令的参数，如PUSH_INT时是一个int值
};

/*************************************************************
 *  4. 定义YVM的执行上下文
 *     包含一个栈、指令指针、局部计数器等信息
 *************************************************************/
class YVMContext {
public:
    std::vector<int> stack; // 用于存放整数的栈
    size_t ip;             // instruction pointer
    bool finished;         // 是否结束
    int loopCounter;       // 用于记录LOOP_START/LOOP_END之间的循环执行次数
    bool jitOptimized;     // 是否已经触发过"JIT"
    int execCount;         // 记录该段字节码已经执行的次数(用于伪触发JIT)

    YVMContext()
      : ip(0),
        finished(false),
        loopCounter(0),
        jitOptimized(false),
        execCount(0)
    {
        stack.reserve(1024);
    }
};

/*************************************************************
 *  5. YVM 的"JIT"操作：在某些条件下替换部分操作逻辑
 *     这里只是模拟：若检测到CPU特性支持，就把ADD,MUL等操作改为"快速模式"
 *************************************************************/
struct JITInfo {
    bool fastAdd;  // 是否使用SIMD加法(伪)
    bool fastMul;  // 是否使用SIMD乘法(伪)
};

JITInfo doJITOptimization(CPUFeature feature) {
    JITInfo info{false, false};
    switch(feature) {
        case CPUFeature::SSE:
        case CPUFeature::AVX:
        case CPUFeature::AVX2:
            // 如果检测到SSE/AVX，假装可以对ADD,MUL进行向量化
            info.fastAdd = true;
            info.fastMul = true;
            break;
        case CPUFeature::NONE:
        default:
            // 不做优化
            break;
    }
    return info;
}

/*************************************************************
 *  6. YVM 执行函数(解释器)
 *     当某段字节码多次执行后，我们就可能进行一次"JIT"
 *************************************************************/
class YVMInterpreter {
public:
    YVMInterpreter(const std::vector<YVMInstruction>& code)
      : m_code(code) {}

    void run(YVMContext& ctx, JITInfo& jitInfo) {
        // 一直执行，直到finished
        while(!ctx.finished) {
            if (ctx.ip >= m_code.size()) {
                if (ENABLE_VERBOSE) {
                    std::cout << "[WARN] IP 超过字节码长度，强制结束\n";
                }
                ctx.finished = true;
                break;
            }
            const YVMInstruction& instr = m_code[ctx.ip];
            executeInstruction(instr, ctx, jitInfo);
            ctx.ip++;
        }
    }

private:
    const std::vector<YVMInstruction>& m_code;

    void executeInstruction(const YVMInstruction& instr, YVMContext& ctx, JITInfo& jitInfo) {
        // 每执行一条指令，就统计一次
        ctx.execCount++;

        if (ctx.execCount >= HOT_THRESHOLD && !ctx.jitOptimized) {
            // 触发"JIT"
            CPUFeature f = detectCPUFeature();
            JITInfo newInfo = doJITOptimization(f);
            if (ENABLE_VERBOSE) {
                std::cout << "[JIT] Hot threshold reached! CPUFeature=" << (int)f
                          << ", fastAdd=" << newInfo.fastAdd
                          << ", fastMul=" << newInfo.fastMul
                          << "\n";
            }
            jitInfo = newInfo;
            ctx.jitOptimized = true;
        }

        switch(instr.opcode) {
            case YVMOpcode::PUSH_INT:
                if (ENABLE_VERBOSE) {
                    std::cout << "[DEBUG] PUSH_INT " << instr.param << "\n";
                }
                ctx.stack.push_back(instr.param);
                break;
            case YVMOpcode::ADD:
                doAdd(ctx, jitInfo);
                break;
            case YVMOpcode::MUL:
                doMul(ctx, jitInfo);
                break;
            case YVMOpcode::PRINT:
                doPrint(ctx);
                break;
            case YVMOpcode::LOOP_START:
                if (ENABLE_VERBOSE) {
                    std::cout << "[DEBUG] LOOP_START param=" << instr.param << "\n";
                }
                // param 表示要循环多少次
                ctx.loopCounter = instr.param;
                break;
            case YVMOpcode::LOOP_END:
                if (ENABLE_VERBOSE) {
                    std::cout << "[DEBUG] LOOP_END -> loopCounter=" << ctx.loopCounter << "\n";
                }
                if (ctx.loopCounter > 1) {
                    // 继续循环
                    ctx.loopCounter--;
                    // 跳回到LOOP_START之后的一条指令
                    // 先找到对应LOOP_START
                    // (简化处理：假设LOOP_START必定在LOOP_END之前且只有一个loop)
                    jumpBackToLoopStart(ctx);
                }
                break;
            case YVMOpcode::SLEEP_MS:
                if (ENABLE_VERBOSE) {
                    std::cout << "[DEBUG] SLEEP_MS " << instr.param << "\n";
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(instr.param));
                break;
            case YVMOpcode::JIT_HINT:
                if (ENABLE_VERBOSE) {
                    std::cout << "[DEBUG] JIT_HINT encountered.\n";
                }
                // 这里不做任何事情，只是提示
                break;
            case YVMOpcode::END:
                if (ENABLE_VERBOSE) {
                    std::cout << "[DEBUG] END\n";
                }
                ctx.finished = true;
                break;
            default:
                if (ENABLE_VERBOSE) {
                    std::cout << "[ERROR] 未知指令\n";
                }
                ctx.finished = true;
                break;
        }
    }

    void doAdd(YVMContext& ctx, const JITInfo& jitInfo) {
        if (ctx.stack.size() < 2) {
            std::cout << "[ERROR] ADD指令时，栈空间不足\n";
            ctx.finished = true;
            return;
        }
        int b = ctx.stack.back(); ctx.stack.pop_back();
        int a = ctx.stack.back(); ctx.stack.pop_back();
        int result = 0;
        if (jitInfo.fastAdd) {
            // SIMD操作
            if (ENABLE_VERBOSE) {
                std::cout << "[DEBUG] fastAdd enabled => SSE/AVX(伪)\n";
            }
            result = a + b; // 这里还是做普通加法，只是打印日志
        } else {
            result = a + b;
        }
        ctx.stack.push_back(result);
        if (ENABLE_VERBOSE) {
            std::cout << "[DEBUG] ADD => " << a << " + " << b << " = " << result << "\n";
        }
    }

    void doMul(YVMContext& ctx, const JITInfo& jitInfo) {
        if (ctx.stack.size() < 2) {
            std::cout << "[ERROR] MUL指令时，栈空间不足\n";
            ctx.finished = true;
            return;
        }
        int b = ctx.stack.back(); ctx.stack.pop_back();
        int a = ctx.stack.back(); ctx.stack.pop_back();
        int result = 0;
        if (jitInfo.fastMul) {
            // SIMD操作
            if (ENABLE_VERBOSE) {
                std::cout << "[DEBUG] fastMul enabled => SSE/AVX(伪)\n";
            }
            result = a * b; // 同理，实际还只是普通乘法
        } else {
            result = a * b;
        }
        ctx.stack.push_back(result);
        if (ENABLE_VERBOSE) {
            std::cout << "[DEBUG] MUL => " << a << " * " << b << " = " << result << "\n";
        }
    }

    void doPrint(YVMContext& ctx) {
        if (ctx.stack.empty()) {
            std::cout << "[ERROR] PRINT指令时，栈为空\n";
            ctx.finished = true;
            return;
        }
        int val = ctx.stack.back();
        ctx.stack.pop_back();
        std::cout << "[OUTPUT] " << val << "\n";
    }

    void jumpBackToLoopStart(YVMContext& ctx) {
        // 找到LOOP_START
        // 从当前指令往前找
        for (int i = static_cast<int>(ctx.ip) - 1; i >= 0; --i) {
            if (m_code[i].opcode == YVMOpcode::LOOP_START) {
                // 跳到LOOP_START后面的指令
                ctx.ip = i + 1;
                return;
            }
        }
        // 如果没找到，就结束
        if (ENABLE_VERBOSE) {
            std::cout << "[WARN] jumpBackToLoopStart时未找到LOOP_START\n";
        }
        ctx.finished = true;
    }
};

/*************************************************************
 *  7. 模拟一个完整的YVM程序
 *     定义若干字节码，包含循环、加法、乘法、延时等等
 *************************************************************/
std::vector<YVMInstruction> createProgram1() {
    // 程序功能：计算 (3+4)*2, 打印，然后循环执行几次加法，最后结束
    // 并在中间插入SLEEP_MS等操作，让多线程并行更明显
    // 另外插入一条JIT_HINT指令，表明这里可以考虑用JIT
    std::vector<YVMInstruction> code;
    code.reserve(50);

    // PUSH_INT 3
    code.push_back({YVMOpcode::PUSH_INT, 3});
    // PUSH_INT 4
    code.push_back({YVMOpcode::PUSH_INT, 4});
    // ADD => (3+4)
    code.push_back({YVMOpcode::ADD, 0});
    // PUSH_INT 2
    code.push_back({YVMOpcode::PUSH_INT, 2});
    // MUL => (3+4)*2
    code.push_back({YVMOpcode::MUL, 0});
    // PRINT => 输出14
    code.push_back({YVMOpcode::PRINT, 0});

    // JIT_HINT => 提示后续可能会使用JIT
    code.push_back({YVMOpcode::JIT_HINT, 0});

    // LOOP_START param=3 => 循环3次
    code.push_back({YVMOpcode::LOOP_START, 3});
    // PUSH_INT 10
    code.push_back({YVMOpcode::PUSH_INT, 10});
    // PUSH_INT 20
    code.push_back({YVMOpcode::PUSH_INT, 20});
    // ADD => 30
    code.push_back({YVMOpcode::ADD, 0});
    // PRINT => 输出30
    code.push_back({YVMOpcode::PRINT, 0});
    // SLEEP_MS 50
    code.push_back({YVMOpcode::SLEEP_MS, 50});
    // LOOP_END
    code.push_back({YVMOpcode::LOOP_END, 0});

    // END
    code.push_back({YVMOpcode::END, 0});

    return code;
}

/*************************************************************
 *  8. 再来一个示例程序：多次加法、延时、打印
 *     方便演示多线程时每个线程都会执行不同的字节码
 *************************************************************/
std::vector<YVMInstruction> createProgram2() {
    // 功能：先 PUSH_INT 1，PUSH_INT 2，ADD => 3，打印
    // 然后LOOP_START(2) => 每次PUSH_INT 5, ADD, 打印
    // 结束
    std::vector<YVMInstruction> code;
    code.reserve(30);

    code.push_back({YVMOpcode::PUSH_INT, 1});
    code.push_back({YVMOpcode::PUSH_INT, 2});
    code.push_back({YVMOpcode::ADD, 0});
    code.push_back({YVMOpcode::PRINT, 0}); // 输出3

    code.push_back({YVMOpcode::LOOP_START, 2});
    // 每次循环都栈顶加5
    code.push_back({YVMOpcode::PUSH_INT, 5});
    code.push_back({YVMOpcode::ADD, 0});
    code.push_back({YVMOpcode::PRINT, 0});
    code.push_back({YVMOpcode::SLEEP_MS, 30});
    code.push_back({YVMOpcode::LOOP_END, 0});

    // END
    code.push_back({YVMOpcode::END, 0});

    return code;
}

/*************************************************************
 *  9. 多线程执行：创建两个YVMContext，分别跑program1和program2
 *     演示在多核CPU上并行执行YVM
 *************************************************************/
void yvmThreadWorker(const std::vector<YVMInstruction>& code, int threadId) {
    if (ENABLE_VERBOSE) {
        std::cout << "[THREAD " << threadId << "] 开始执行YVM程序...\n";
    }
    YVMContext ctx;
    JITInfo jitInfo{false, false};
    YVMInterpreter interpreter(code);
    interpreter.run(ctx, jitInfo);
    if (ENABLE_VERBOSE) {
        std::cout << "[THREAD " << threadId << "] 结束YVM程序\n";
    }
}

/*************************************************************
 *  10. 主函数
 *      - 创建两个字节码程序
 *      - 启动两个线程并行执行
 *      - 等待线程结束
 *************************************************************/
int main() {
    std::cout << "========== YVM Hardware Adapt & Optimize Demo ==========\n";

    // 先模拟一下硬件特性检测
    CPUFeature feature = detectCPUFeature();
    std::cout << "CPUFeature detected: ";
    switch(feature) {
        case CPUFeature::NONE:
            std::cout << "NONE\n"; break;
        case CPUFeature::SSE:
            std::cout << "SSE\n"; break;
        case CPUFeature::AVX:
            std::cout << "AVX\n"; break;
        case CPUFeature::AVX2:
            std::cout << "AVX2\n"; break;
    }

    // 创建两段字节码
    auto code1 = createProgram1();
    auto code2 = createProgram2();

    std::thread t1(yvmThreadWorker, std::cref(code1), 1);
    std::thread t2(yvmThreadWorker, std::cref(code2), 2);

    t1.join();
    t2.join();

    std::cout << "========== All YVM Threads Finished ==========\n";
    return 0;
}
