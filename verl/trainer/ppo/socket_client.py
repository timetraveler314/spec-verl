import socket
import struct
import threading
import queue
import numpy as np
import torch
import os

class HistorySocketClient:
    def __init__(self, sock_path="/tmp/vllm_cpp_proposer.sock"):
        self.sock_path = sock_path
        self.queue = queue.Queue(maxsize=1000)
        self.running = True
        self.sock = None

        self.sender_thread = threading.Thread(target=self._send_loop, daemon=True)
        self.sender_thread.start()

    def _connect(self):
        try:
            if ":" in self.sock_path:
                host, port = self.sock_path.split(":")
                self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.sock.connect((host, int(port)))
            else:
                self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                self.sock.connect(self.sock_path)
            print(f"[HistoryClient] Connected to {self.sock_path}")
        except Exception as e:
            print(f"[HistoryClient] Connection failed: {e}")
            self.sock = None

    def send_batch(self, rollout_n, prompts_ids, responses_ids, rewards, epoch):
        if self.queue.full():
            print("[HistoryClient] Warning: Queue full, dropping history data!")
            return
        print(f"[HistoryClient] Queueing batch")
        self.queue.put((rollout_n, prompts_ids, responses_ids, rewards, epoch))
        # print(f"[HistoryClient] Sending batch of size {len(rewards)} which is just {rewards}")

        # if self.sock is None:
        #     print(f"[HistoryClient] reconnecting to socket...")
        #     self._connect()
        #     if self.sock is None:
        #         print(f"[HistoryClient] fail to connect to socket, dropping this batch...")
        #         return # drop this batch
        # print(f"[HistoryClient] start packing data...")

        # # payload = self._pack_data(rollout_n, prompts_ids, responses_ids, rewards)
        # self._pack_data(rollout_n, prompts_ids, responses_ids, rewards)
        # # print(f"[HistoryClient] payload size: {len(payload)} bytes")
                
        # #self.sock.sendall(payload)
        # # print(f"[HistoryClient] finish Sending batch of rewards {rewards}")

    def _pack_data(self, rollout_n, prompts, responses, rewards, epoch):
        with torch.no_grad():
            rewards = rewards.sum(dim=-1).detach().cpu().numpy()
        rewards = rewards * (2.5 ** epoch)
        # support prompts being numpy.ndarray (possibly dtype=object) or Python list
        try:
            batch_len = prompts.shape[0]
        except Exception:
            batch_len = len(prompts)
        batch_size = batch_len

        # print("[HistoryClient] rewards:", rewards)

        for i in range(batch_size):
            p = prompts[i]
            # normalize prompt into a plain Python list of ints
            if hasattr(p, "tolist"):
                prompt_list = p.tolist()
            elif isinstance(p, (list, tuple)):
                prompt_list = list(p)
            elif isinstance(p, np.ndarray):
                prompt_list = p.tolist()
            else:
                # fallback: try to coerce to list
                try:
                    prompt_list = list(p)
                except Exception:
                    prompt_list = [p]

            # 2. 原有逻辑
            prompt_str_repr = str(prompt_list).encode('utf-8')
            # 输出 prompt_str_repr
            # print("verl trainer insert prompt:", prompt_str_repr)
            
            # 3. MD5 计算
            import hashlib
            raw_bytes = hashlib.md5(prompt_str_repr).digest()
            
            # 4. 解包为 unsigned long long (little-endian)
            prompt_hash = struct.unpack('<Q', raw_bytes[:8])[0]
            for j in range(rollout_n):
                buffer = []
                r = responses[i * rollout_n + j]
                score = rewards[i * rollout_n + j]
                # Header
                buffer.append(struct.pack("I", 2))
                # Response length
                buffer.append(struct.pack("I", len(r)))
                # Prompt Hash, in uint64
                buffer.append(struct.pack("Q", prompt_hash))
                # Reward, in float64
                buffer.append(struct.pack("d", float(score)))
                # Full Response
                buffer.append(r.cpu().numpy().astype('int32').tobytes())
                # print the size of buffer
                data_to_send = b"".join(buffer)
                print("[HistoryClient] starts to send id=", i * rollout_n + j, " len=", len(data_to_send))
                self.sock.sendall(data_to_send)
                print("[HistoryClient] finish sending id=", i * rollout_n + j)

        # return b"".join(buffer)

    def _send_loop(self):
        """后台消费者线程"""
        self._connect()
        while self.running:
            try:
                item = self.queue.get()
                if item is None: break
                
                rollout_n, prompts, responses, rewards, epoch = item
                print(f"[HistoryClient] Sending batch")

                if self.sock is None:
                    print(f"[HistoryClient] reconnecting to socket...")
                    self._connect()
                    if self.sock is None:
                        self.queue.task_done()
                        continue
                print(f"[HistoryClient] start packing data...")

                # payload = self._pack_data(rollout_n, prompts, responses, rewards)
                # print(f"[HistoryClient] payload size: {len(payload)} bytes")
                
                # self.sock.sendall(payload)
                self._pack_data(rollout_n, prompts, responses, rewards, epoch)
                print(f"[HistoryClient] finish Sending batch")
                self.queue.task_done()
                
            except Exception as e:
                print(f"[HistoryClient] Error sending data: {e}")
                if self.sock:
                    self.sock.close()
                self.sock = None