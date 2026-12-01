# Colab 环境部署

在本地 VS Code 编辑代码，用 Colab 的 GPU 做日常调试。SwanLab 用来查看训练曲线和比较实验，Google Drive 用来保存原始日志、训练检查点和导出的权重。Colab 的运行时可能回收，新的会话需要重新挂载 Drive、准备代码和安装依赖。 [Colab 资源与存储说明](https://research.google.com/colaboratory/faq.html)

下面可以先跑一个很小的 PyTorch 实验，验证从 VS Code 到云端、再从 Drive 恢复的完整流程。项目的机器人仿真器和训练框架将在选题后确定，正式安装命令以所选框架的兼容版本为准。 [课程技术要求](../requirements/technical.md)

## 阅读顺序

1. [在 VS Code 连接 Colab GPU](./colab/connect-gpu.md)，选择 GPU 并验证 notebook 在远端执行。
2. [挂载 Google Drive](./colab/mount-drive.md)，设置日志、检查点和权重的保存位置。
3. [用 SwanLab 记录实验](./colab/swanlab.md)，配置凭据并验证日志上传。
4. [跑通保存和断点续训](./colab/resume-training.md)，先训练 5 步，再换一个运行时恢复到第 10 步。
5. [接入正式机器人训练](./colab/robot-training.md)，把检查点与续训流程接到选定的仿真框架。
