# robot_ai 图像检测链路

`/camera/color/image_raw` → ROS 2 接收回调 → 预处理线程 → RKNN 推理和后处理线程 → `/detections`。仅当开启标注且有人订阅 `/detection_image` 时才复制图像并在输出消息上绘制。

- 订阅使用 SensorDataQoS，历史深度为 1。预处理和推理前各留一个待处理位置。新帧覆盖该位置的旧帧，已取走的帧继续处理。适用于实时检测，不保证逐帧输出。
- 预处理线程持有 `toCvShare` 的返回对象。兼容的 RGB8 输入共享消息数据，其他编码可能触发转换。缩放结果直接写入模型输入区域，其余部分补黑。
- 输入池在启动时分配 4 块连续的 RGB 缓冲区。每块的字节数为模型宽 × 高 × 3。预处理、排队和推理通过移动独占句柄交接，退出作用域或被替换时自动归还。此池不包含 ROS 消息及 RKNN 输出。
- 推理线程独占 RKNN 上下文，直接把池内地址交给 `rknn_inputs_set`。模型须为单张 NHWC 三通道输入和当前 YOLO 解码器对应的 9 路输出。DDS、RKNN 运行时内部仍可能复制数据。

## 验证

在本目录下执行以下命令，可在 ROS 2 Humble 主机上使用模拟 RKNN 接口测试。测试配置不会安装推理节点。开发板常规构建使用默认配置及真实 `librknnrt`。

```bash
source /opt/ros/humble/setup.bash
build=$(mktemp -d)
cmake -S . -B "$build" -DROBOT_AI_TEST_ONLY=ON -DBUILD_TESTING=ON
cmake --build "$build" -j2
ROS_LOCALHOST_ONLY=1 ctest --test-dir "$build" --output-on-failure
```

## 板端观测

相机运行后启动 `ros2 launch robot_ai ai.launch.py`。每成功发布 100 帧检测结果记录一次统计。

| 日志字段 | 含义 |
|---|---|
| callback->detections mean / p99 | 本窗口从收到回调到发布检测结果的平均耗时和第 99 百分位耗时，单位 ms，含节点内排队，不含标注绘制 |
| inference | 本窗口 RKNN 调用平均耗时，单位 ms，含输入提交和输出获取 |
| last_age | 最后一帧从消息时间戳至统计时的年龄，单位 ms，需要同一时钟，缺失或时间倒置显示 -1 |
| received / dropped(raw/ready/pool) | 累计回调数、预处理前被替换数、推理前被替换数和无可用缓冲区次数，不包含相机或 DDS 侧丢帧 |
| errors / pool_peak | 累计异常次数和已同时借出的缓冲区峰值 |

对比优化前后时使用同一段录制输入、模型和板端频率设置，分别测量开启和关闭标注订阅时的检测帧率、进程 CPU、常驻内存和消息年龄。旧版本的逐帧日志只覆盖推理调用，不能直接与新版本回调到发布的延迟比较。
