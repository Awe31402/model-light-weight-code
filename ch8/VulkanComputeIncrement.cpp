// 8.3.1 Vulkan的低级控制与优化
/****************************************************
 *  VulkanComputeIncrement.cpp
 *  
 *  演示：使用Vulkan进行一次简单的计算操作：
 *       将GPU中的整数数组每个元素加1，并同步回CPU。
 *
 *  编译方法示例（Linux）：
 *       g++ -std=c++17 VulkanComputeIncrement.cpp -o VulkanComputeIncrement -lvulkan
 *
 ****************************************************/

#include <vulkan/vulkan.h>
#include <iostream>
#include <vector>
#include <cstring>   // 用于memcpy
#include <cassert>

// 这里只是简单的演示shader，实际应使用编译好的SPIR-V字节码。
// 在真实项目中需要提供外部的.spv文件，或者使用编译器将下列字符串编译成SPIR-V。
// 下面是一段简单的GLSL计算着色器源码，演示将数组每个元素加1。
static const char* gComputeShaderGLSL = R"(
#version 450
layout(local_size_x = 64) in; // 每个工作组包含64个线程
layout(set = 0, binding = 0) buffer Data {
    int elements[];
} buf;

void main() {
    uint idx = gl_GlobalInvocationID.x;
    buf.elements[idx] = buf.elements[idx] + 1;
}
)";

// 在实际生产中应使用 glslc 编译为 SPIR-V 字节码，这里为了演示，
// 我们假设已有一个预编译完成的字节码数组(伪造的示例，不可直接执行)。
static const uint32_t gFakeSpvCode[] =
{
    0x07230203, 0x00010000, // ... (此处省略大量SPIR-V字节码)
    0x00000000
};

// 工具函数：查找满足需求的队列族
uint32_t findComputeQueueFamilyIndex(VkPhysicalDevice physicalDevice) {
    uint32_t queueFamilyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &queueFamilyCount, nullptr);
    std::vector<VkQueueFamilyProperties> queueFamilies(queueFamilyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &queueFamilyCount, queueFamilies.data());

    for (uint32_t i = 0; i < queueFamilyCount; i++) {
        // 找到支持VK_QUEUE_COMPUTE_BIT的队列族
        if (queueFamilies[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            return i;
        }
    }
    // 简单处理，若找不到，则返回0
    return 0;
}

int main() {
    // 1. 创建Vulkan实例
    VkInstance instance;
    {
        VkApplicationInfo appInfo{};
        appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        appInfo.pApplicationName = "ComputeIncrement";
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

    // 2. 选择物理设备
    uint32_t deviceCount = 0;
    vkEnumeratePhysicalDevices(instance, &deviceCount, nullptr);
    assert(deviceCount > 0 && "No Vulkan-supported GPU found!");
    std::vector<VkPhysicalDevice> physicalDevices(deviceCount);
    vkEnumeratePhysicalDevices(instance, &deviceCount, physicalDevices.data());

    // 简单选取第一个物理设备
    VkPhysicalDevice physicalDevice = physicalDevices[0];

    // 3. 查找Compute队列
    uint32_t computeQueueFamilyIndex = findComputeQueueFamilyIndex(physicalDevice);

    // 4. 创建逻辑设备及队列
    VkDevice device;
    VkQueue computeQueue;
    {
        float queuePriority = 1.0f;
        VkDeviceQueueCreateInfo queueCreateInfo{};
        queueCreateInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queueCreateInfo.queueFamilyIndex = computeQueueFamilyIndex;
        queueCreateInfo.queueCount = 1;
        queueCreateInfo.pQueuePriorities = &queuePriority;

        VkDeviceCreateInfo deviceCreateInfo{};
        deviceCreateInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        deviceCreateInfo.queueCreateInfoCount = 1;
        deviceCreateInfo.pQueueCreateInfos = &queueCreateInfo;

        VkResult result = vkCreateDevice(physicalDevice, &deviceCreateInfo, nullptr, &device);
        assert(result == VK_SUCCESS && "Failed to create logical device!");
        vkGetDeviceQueue(device, computeQueueFamilyIndex, 0, &computeQueue);
    }

    // 5. 创建缓冲区并分配内存（用于存储整数数组）
    const size_t elementCount = 128; // 演示用128个整数
    const VkDeviceSize bufferSize = elementCount * sizeof(int);

    VkBuffer buffer;
    VkDeviceMemory bufferMemory;
    {
        VkBufferCreateInfo bufferCreateInfo{};
        bufferCreateInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bufferCreateInfo.size = bufferSize;
        bufferCreateInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bufferCreateInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        vkCreateBuffer(device, &bufferCreateInfo, nullptr, &buffer);

        VkMemoryRequirements memReq;
        vkGetBufferMemoryRequirements(device, buffer, &memReq);

        // 这里选择内存类型非常简化，只是示例
        // 在真实项目中需要匹配memReq.memoryTypeBits和HOST_VISIBLE等需求
        VkMemoryAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocInfo.allocationSize = memReq.size;
        allocInfo.memoryTypeIndex = 0; // 简化处理，默认使用index=0类型

        vkAllocateMemory(device, &allocInfo, nullptr, &bufferMemory);
        vkBindBufferMemory(device, buffer, bufferMemory, 0);
    }

    // 6. 初始化缓冲区数据(将CPU数据拷贝到GPU buffer)
    {
        // 显示映射设备内存，然后对其写入数据
        void* dataPtr = nullptr;
        vkMapMemory(device, bufferMemory, 0, bufferSize, 0, &dataPtr);
        int* intData = (int*)dataPtr;
        for (size_t i = 0; i < elementCount; i++) {
            intData[i] = static_cast<int>(i);
        }
        vkUnmapMemory(device, bufferMemory);
    }

    // 7. 创建DescriptorSetLayout, PipelineLayout, Pipeline(Compute)
    VkPipelineLayout pipelineLayout;
    VkPipeline computePipeline;
    {
        // a) DescriptorSetLayout
        VkDescriptorSetLayoutBinding layoutBinding{};
        layoutBinding.binding = 0;
        layoutBinding.descriptorCount = 1;
        layoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        layoutBinding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        VkDescriptorSetLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        layoutInfo.bindingCount = 1;
        layoutInfo.pBindings = &layoutBinding;

        VkDescriptorSetLayout descriptorSetLayout;
        vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &descriptorSetLayout);

        // b) PipelineLayout
        VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
        pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pipelineLayoutInfo.setLayoutCount = 1;
        pipelineLayoutInfo.pSetLayouts = &descriptorSetLayout;
        vkCreatePipelineLayout(device, &pipelineLayoutInfo, nullptr, &pipelineLayout);

        // c) Create Compute Shader Module (此处使用伪造的SPIR-V来演示)
        VkShaderModuleCreateInfo shaderModuleInfo{};
        shaderModuleInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        shaderModuleInfo.codeSize = sizeof(gFakeSpvCode);
        shaderModuleInfo.pCode = gFakeSpvCode;

        VkShaderModule computeShaderModule;
        vkCreateShaderModule(device, &shaderModuleInfo, nullptr, &computeShaderModule);

        // d) Compute Pipeline
        VkPipelineShaderStageCreateInfo stageInfo{};
        stageInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stageInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        stageInfo.module = computeShaderModule;
        stageInfo.pName = "main";

        VkComputePipelineCreateInfo pipelineInfo{};
        pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        pipelineInfo.stage = stageInfo;
        pipelineInfo.layout = pipelineLayout;

        vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &computePipeline);

        // 清理shader module
        vkDestroyShaderModule(device, computeShaderModule, nullptr);

        // 示例中仅存储DescriptorSetLayout到pipelineLayout的关联，这里不实际创建Descriptor Set
        // 因为我们直接对Buffer进行内存映射来读写数据
        vkDestroyDescriptorSetLayout(device, descriptorSetLayout, nullptr);
    }

    // 8. 创建命令池与命令缓冲
    VkCommandPool commandPool;
    VkCommandBuffer commandBuffer;
    {
        VkCommandPoolCreateInfo poolCreateInfo{};
        poolCreateInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        poolCreateInfo.queueFamilyIndex = computeQueueFamilyIndex;
        vkCreateCommandPool(device, &poolCreateInfo, nullptr, &commandPool);

        VkCommandBufferAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocInfo.commandPool = commandPool;
        allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocInfo.commandBufferCount = 1;
        vkAllocateCommandBuffers(device, &allocInfo, &commandBuffer);
    }

    // 9. 录制命令缓冲
    {
        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkBeginCommandBuffer(commandBuffer, &beginInfo);

        // 绑定管线
        vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, computePipeline);

        // 这里为了演示简化，不使用DescriptorSets，假定Shader能够直接访问我们的Buffer。
        // 注意：在实际项目中，这种做法是不可行的，需要给Shader绑定合法的Descriptor Set。
        // 这里只是演示低级接口和pipeline绑定的流程。

        // 启动计算着色器，假设它会对buffer内的所有元素进行加1
        vkCmdDispatch(commandBuffer, (uint32_t)((elementCount + 63) / 64), 1, 1);

        // 我们假设这里需要进行一次内存屏障，确保计算Shader写回的数据在后续可以正确读取
        VkMemoryBarrier memoryBarrier{};
        memoryBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        memoryBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        memoryBarrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;

        vkCmdPipelineBarrier(
            commandBuffer,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, // 等待Compute Shader执行结束
            VK_PIPELINE_STAGE_HOST_BIT,           // 等待主机读取
            0,
            1, &memoryBarrier,
            0, nullptr,
            0, nullptr
        );

        vkEndCommandBuffer(commandBuffer);
    }

    // 10. 提交命令并等待完成
    {
        VkSubmitInfo submitInfo{};
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &commandBuffer;

        vkQueueSubmit(computeQueue, 1, &submitInfo, VK_NULL_HANDLE);
        vkQueueWaitIdle(computeQueue);
    }

    // 11. 从缓冲区中读取结果
    {
        void* dataPtr = nullptr;
        vkMapMemory(device, bufferMemory, 0, bufferSize, 0, &dataPtr);
        int* intData = (int*)dataPtr;
        std::cout << "Result of compute: ";
        for (size_t i = 0; i < elementCount; i++) {
            std::cout << intData[i] << " ";
        }
        std::cout << std::endl;
        vkUnmapMemory(device, bufferMemory);
    }

    // 12. 资源清理
    {
        vkDestroyCommandPool(device, commandPool, nullptr);
        vkDestroyPipeline(device, computePipeline, nullptr);
        vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
        vkDestroyBuffer(device, buffer, nullptr);
        vkFreeMemory(device, bufferMemory, nullptr);
        vkDestroyDevice(device, nullptr);
        vkDestroyInstance(instance, nullptr);
    }

    return 0;
}
