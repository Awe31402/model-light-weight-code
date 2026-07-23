// 8.3.3 图形与计算并行加速的结合
/****************************************************
 *  ParallelGraphicsCompute.cpp
 *
 *  演示：在Vulkan中同时使用图形队列和计算队列，
 *       并通过信号量(Semaphore)和栅栏(Fence)进行同步，
 *       展示图形与计算流水线的并行与正确性。
 *
 *  编译方法示例（Linux）：
 *       g++ -std=c++17 ParallelGraphicsCompute.cpp -o ParallelGraphicsCompute -lvulkan
 *
 ****************************************************/

#include <vulkan/vulkan.h>
#include <iostream>
#include <vector>
#include <cstring>   // for memcpy
#include <cassert>

// 全局辅助函数：查找满足需求的队列族索引
// typeBits：VkQueueFlagBits，如图形队列需要VK_QUEUE_GRAPHICS_BIT
uint32_t findQueueFamilyIndex(VkPhysicalDevice physicalDevice, VkQueueFlags flags)
{
    uint32_t queueFamilyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &queueFamilyCount, nullptr);
    std::vector<VkQueueFamilyProperties> queueFamilies(queueFamilyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &queueFamilyCount, queueFamilies.data());

    for (uint32_t i = 0; i < queueFamilyCount; i++)
    {
        if ((queueFamilies[i].queueFlags & flags) == flags)
        {
            return i;
        }
    }
    return 0; // 简化处理，若找不到匹配则返回0
}

int main()
{
    /************************************************
     * 1. 创建Vulkan实例
     ************************************************/
    VkInstance instance;
    {
        VkApplicationInfo appInfo{};
        appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        appInfo.pApplicationName = "ParallelGraphicsCompute";
        appInfo.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
        appInfo.pEngineName = "NoEngine";
        appInfo.engineVersion = VK_MAKE_VERSION(1, 0, 0);
        appInfo.apiVersion = VK_API_VERSION_1_1;

        VkInstanceCreateInfo createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        createInfo.pApplicationInfo = &appInfo;

        VkResult result = vkCreateInstance(&createInfo, nullptr, &instance);
        assert(result == VK_SUCCESS && "Failed to create VkInstance!");
    }

    /************************************************
     * 2. 选择物理设备
     ************************************************/
    uint32_t deviceCount = 0;
    vkEnumeratePhysicalDevices(instance, &deviceCount, nullptr);
    assert(deviceCount > 0 && "No Vulkan-supported GPU found!");
    std::vector<VkPhysicalDevice> physicalDevices(deviceCount);
    vkEnumeratePhysicalDevices(instance, &deviceCount, physicalDevices.data());

    // 简化选取第一个物理设备
    VkPhysicalDevice physicalDevice = physicalDevices[0];

    /************************************************
     * 3. 查找队列族：图形与计算
     ************************************************/
    uint32_t graphicsQueueFamilyIndex = findQueueFamilyIndex(physicalDevice, VK_QUEUE_GRAPHICS_BIT);
    uint32_t computeQueueFamilyIndex  = findQueueFamilyIndex(physicalDevice, VK_QUEUE_COMPUTE_BIT);

    /************************************************
     * 4. 创建逻辑设备及图形/计算队列
     ************************************************/
    VkDevice device;
    VkQueue graphicsQueue, computeQueue;
    {
        float queuePriority = 1.0f;

        // 我们要同时创建两个队列：一个图形队列，一个计算队列
        // 如果图形队列和计算队列是同一个family，也可以只创建一个队列
        // 这里演示多队列的情况
        std::vector<VkDeviceQueueCreateInfo> queueCreateInfos;

        VkDeviceQueueCreateInfo graphicsQueueCreateInfo{};
        graphicsQueueCreateInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        graphicsQueueCreateInfo.queueFamilyIndex = graphicsQueueFamilyIndex;
        graphicsQueueCreateInfo.queueCount = 1;
        graphicsQueueCreateInfo.pQueuePriorities = &queuePriority;
        queueCreateInfos.push_back(graphicsQueueCreateInfo);

        // 如果graphicsQueueFamilyIndex 与 computeQueueFamilyIndex不同，则创建计算队列
        if (computeQueueFamilyIndex != graphicsQueueFamilyIndex)
        {
            VkDeviceQueueCreateInfo computeQueueCreateInfo{};
            computeQueueCreateInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            computeQueueCreateInfo.queueFamilyIndex = computeQueueFamilyIndex;
            computeQueueCreateInfo.queueCount = 1;
            computeQueueCreateInfo.pQueuePriorities = &queuePriority;
            queueCreateInfos.push_back(computeQueueCreateInfo);
        }

        VkDeviceCreateInfo deviceCreateInfo{};
        deviceCreateInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        deviceCreateInfo.queueCreateInfoCount = static_cast<uint32_t>(queueCreateInfos.size());
        deviceCreateInfo.pQueueCreateInfos = queueCreateInfos.data();

        VkResult result = vkCreateDevice(physicalDevice, &deviceCreateInfo, nullptr, &device);
        assert(result == VK_SUCCESS && "Failed to create logical device!");

        vkGetDeviceQueue(device, graphicsQueueFamilyIndex, 0, &graphicsQueue);
        vkGetDeviceQueue(device, computeQueueFamilyIndex, 0, &computeQueue);
    }

    /************************************************
     * 5. 创建一个简单的缓冲区，并分配内存
     *    用于演示计算队列对缓冲区进行操作
     ************************************************/
    const size_t elementCount = 32;
    const VkDeviceSize bufferSize = elementCount * sizeof(int);

    VkBuffer buffer;
    VkDeviceMemory bufferMemory;
    {
        VkBufferCreateInfo bufferCreateInfo{};
        bufferCreateInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bufferCreateInfo.size = bufferSize;
        bufferCreateInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                 VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bufferCreateInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        vkCreateBuffer(device, &bufferCreateInfo, nullptr, &buffer);

        VkMemoryRequirements memReq;
        vkGetBufferMemoryRequirements(device, buffer, &memReq);

        // 简化选择类型
        VkMemoryAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocInfo.allocationSize = memReq.size;
        allocInfo.memoryTypeIndex = 0; // 很简化的处理

        vkAllocateMemory(device, &allocInfo, nullptr, &bufferMemory);
        vkBindBufferMemory(device, buffer, bufferMemory, 0);
    }

    /************************************************
     * 6. 初始化缓冲区数据(将CPU数据拷贝到GPU buffer)
     ************************************************/
    {
        void* dataPtr = nullptr;
        vkMapMemory(device, bufferMemory, 0, bufferSize, 0, &dataPtr);
        int* intData = reinterpret_cast<int*>(dataPtr);
        for (size_t i = 0; i < elementCount; i++)
        {
            intData[i] = static_cast<int>(i);
        }
        vkUnmapMemory(device, bufferMemory);
    }

    /************************************************
     * 7. 创建图形和计算所需的命令池
     ************************************************/
    VkCommandPool graphicsCmdPool;
    VkCommandPool computeCmdPool;
    {
        VkCommandPoolCreateInfo poolCreateInfo{};
        poolCreateInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;

        // 图形命令池
        poolCreateInfo.queueFamilyIndex = graphicsQueueFamilyIndex;
        vkCreateCommandPool(device, &poolCreateInfo, nullptr, &graphicsCmdPool);

        // 计算命令池
        poolCreateInfo.queueFamilyIndex = computeQueueFamilyIndex;
        vkCreateCommandPool(device, &poolCreateInfo, nullptr, &computeCmdPool);
    }

    /************************************************
     * 8. 分别分配图形命令缓冲和计算命令缓冲
     ************************************************/
    VkCommandBuffer graphicsCmdBuffer;
    VkCommandBuffer computeCmdBuffer;
    {
        VkCommandBufferAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocInfo.commandBufferCount = 1;

        // 图形
        allocInfo.commandPool = graphicsCmdPool;
        allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        vkAllocateCommandBuffers(device, &allocInfo, &graphicsCmdBuffer);

        // 计算
        allocInfo.commandPool = computeCmdPool;
        vkAllocateCommandBuffers(device, &allocInfo, &computeCmdBuffer);
    }

    /************************************************
     * 9. 录制图形命令缓冲 (极简演示：仅打个“假指令”)
     ************************************************/
    {
        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkBeginCommandBuffer(graphicsCmdBuffer, &beginInfo);

        // 在此处本应有一系列图形渲染命令，如vkCmdBeginRenderPass()、vkCmdBindPipeline()等
        // 这里仅模拟，打印一个信息
        // 由于不进行实际绘图，我们只是一种演示
        // ...
        // [假装进行了一次绘制]
        // ...

        vkEndCommandBuffer(graphicsCmdBuffer);
    }

    /************************************************
     * 10. 录制计算命令缓冲 (极简演示：我们不实际创建Compute Pipeline，
     *     只是模拟在此处做一次数据写操作，最后会使用队列提交测试)
     ************************************************/
    {
        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkBeginCommandBuffer(computeCmdBuffer, &beginInfo);

        // 我们用内存屏障来模拟“在此处执行计算写操作”，
        // 实际中应当有完整的Compute Shader或Dispatch命令
        // 这里只是演示如何在compute队列上并行提交命令
        VkMemoryBarrier memBarrier{};
        memBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        memBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        memBarrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;

        vkCmdPipelineBarrier(
            computeCmdBuffer,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_HOST_BIT,
            0,
            1, &memBarrier,
            0, nullptr,
            0, nullptr
        );

        vkEndCommandBuffer(computeCmdBuffer);
    }

    /************************************************
     * 11. 创建信号量与栅栏，用于在图形和计算队列之间同步
     ************************************************/
    VkSemaphore graphicsFinishSemaphore;  // 图形命令结束后，通知Compute开始
    VkFence computeFinishFence;           // 计算命令结束后，通知主机
    {
        VkSemaphoreCreateInfo semaphoreInfo{};
        semaphoreInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        vkCreateSemaphore(device, &semaphoreInfo, nullptr, &graphicsFinishSemaphore);

        VkFenceCreateInfo fenceInfo{};
        fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        fenceInfo.flags = 0; // 初始状态未发出信号
        vkCreateFence(device, &fenceInfo, nullptr, &computeFinishFence);
    }

    /************************************************
     * 12. 提交图形命令到图形队列，让其执行
     ************************************************/
    {
        VkSubmitInfo submitInfo{};
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &graphicsCmdBuffer;
        
        // 信号量：图形完成后会发出信号
        submitInfo.signalSemaphoreCount = 1;
        VkSemaphore signalSemaphores[] = { graphicsFinishSemaphore };
        submitInfo.pSignalSemaphores = signalSemaphores;

        vkQueueSubmit(graphicsQueue, 1, &submitInfo, VK_NULL_HANDLE);
    }

    /************************************************
     * 13. 提交计算命令到计算队列:
     *     等待图形完成的信号量，再执行计算命令
     ************************************************/
    {
        VkPipelineStageFlags waitStages[] = { VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT };

        VkSubmitInfo submitInfo{};
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &computeCmdBuffer;

        // 等待图形命令完成的信号量
        submitInfo.waitSemaphoreCount = 1;
        VkSemaphore waitSemaphores[] = { graphicsFinishSemaphore };
        submitInfo.pWaitSemaphores = waitSemaphores;
        submitInfo.pWaitDstStageMask = waitStages;

        // 计算完成后用Fence通知CPU
        vkQueueSubmit(computeQueue, 1, &submitInfo, computeFinishFence);
    }

    /************************************************
     * 14. 等待计算队列的Fence，然后读取数据
     ************************************************/
    {
        vkWaitForFences(device, 1, &computeFinishFence, VK_TRUE, UINT64_MAX);

        // 模拟在Compute Shader中对buffer数据进行操作（加2），
        // 但我们这里并未实际编写Compute Shader。
        // 为了演示效果，这里手动模拟加2操作：
        void* dataPtr = nullptr;
        vkMapMemory(device, bufferMemory, 0, bufferSize, 0, &dataPtr);
        int* intData = reinterpret_cast<int*>(dataPtr);
        for (size_t i = 0; i < elementCount; i++)
        {
            // 假设Compute Shader把每个元素加2，做一次简单演示
            intData[i] = intData[i] + 2; 
        }

        // 输出结果
        std::cout << "Data after compute: ";
        for (size_t i = 0; i < elementCount; i++)
        {
            std::cout << intData[i] << " ";
        }
        std::cout << std::endl;

        vkUnmapMemory(device, bufferMemory);
    }

    /************************************************
     * 15. 资源清理
     ************************************************/
    {
        vkDestroySemaphore(device, graphicsFinishSemaphore, nullptr);
        vkDestroyFence(device, computeFinishFence, nullptr);

        vkDestroyCommandPool(device, graphicsCmdPool, nullptr);
        vkDestroyCommandPool(device, computeCmdPool, nullptr);

        vkDestroyBuffer(device, buffer, nullptr);
        vkFreeMemory(device, bufferMemory, nullptr);

        vkDestroyDevice(device, nullptr);
        vkDestroyInstance(instance, nullptr);
    }

    return 0;
}
