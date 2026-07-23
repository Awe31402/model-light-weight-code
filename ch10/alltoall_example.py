# filename: alltoall_example.py

from mpi4py import MPI
import numpy as np

def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    
    # 这里假设每个进程都准备了一份相同大小的数组 send_data
    # 为了便于区分，我们让每个进程的 send_data 初始化为该 rank 的值
    data_size = 3  # 每个进程向其它进程发送的元素数量
    send_data = np.full(data_size, fill_value=rank, dtype=np.int32)
    
    # 准备接收缓冲区。大小等于 size * data_size，每个进程要接收来自 size 个其它进程的分片
    recv_data = np.empty(size * data_size, dtype=np.int32)
    
    # 执行 All-to-All 通信
    # 说明: 每个进程都将 send_data 的一部分发送给所有其它进程，并接收相应部分的数据
    comm.Alltoall(sendbuf=[send_data, MPI.INT],
                  recvbuf=[recv_data, MPI.INT])
    
    # 为了更直观，把接收得到的大数组按进程的切片划分
    # 假设 rank=0, 那么 recv_data[0:data_size] 是它自己发给它自己的数据
    # recv_data[data_size:2*data_size] 是 rank=1 发给它的数据，以此类推
    alltoall_result = []
    for source_rank in range(size):
        start_idx = source_rank * data_size
        end_idx = (source_rank + 1) * data_size
        chunk = recv_data[start_idx:end_idx]
        alltoall_result.append((source_rank, chunk.tolist()))
    
    # 打印本进程的结果
    print(f"[Rank {rank}] recv_data = {recv_data.tolist()}")
    print(f"[Rank {rank}] Detailed: {alltoall_result}")

if __name__ == "__main__":
    main()


# mpirun -np 4 python alltoall_example.py


# mpiexec -n 4 python alltoall_example.py
