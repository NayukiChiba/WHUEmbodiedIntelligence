import { defineConfig } from 'vitepress'

export default defineConfig({
  title: 'Go2 四足机器人强化学习运动控制',
  description: '强化学习与机器人控制课程项目文档',
  lang: 'zh-CN',
  base: process.env.DOCS_BASE || '/',
  themeConfig: {
    nav: [
      { text: '首页', link: '/' },
      { text: '具身智能大作业', link: '/requirements/', activeMatch: '^/requirements/' },
      { text: '项目路线图', link: '/plan/', activeMatch: '^/plan/' },
      { text: '环境部署', link: '/deployment/colab', activeMatch: '^/deployment/' }
    ],
    sidebar: {
      '/requirements/': [
        {
          text: '具身智能大作业',
          items: [
            { text: '作业总览', link: '/requirements/' },
            { text: '赛道与选题', link: '/requirements/tracks' },
            { text: '技术与实验要求', link: '/requirements/technical' },
            { text: '进度与评分', link: '/requirements/schedule' },
            { text: '提交与学术规范', link: '/requirements/submission' }
          ]
        },
        {
          text: '查阅资料',
          items: [
            { text: '常见问题', link: '/requirements/faq' },
            { text: '参考论文', link: '/requirements/references' },
            { text: '术语表', link: '/requirements/glossary' }
          ]
        }
      ],
      '/plan/': [
        {
          text: '项目路线图',
          items: [
            { text: '总览', link: '/plan/' },
            { text: 'M1 环境跑通', link: '/plan/m1-environment' },
            { text: 'M2 基线结果与改进方案', link: '/plan/m2-baseline' },
            { text: 'M3 速度跟踪改进与实验计划', link: '/plan/m3-experiments' },
            { text: 'Go2 对照实验记录', link: '/plan/go2study' },
            { text: 'M4 最终提交', link: '/plan/m4-submission' }
          ]
        }
      ],
      '/deployment/': [
        {
          text: 'Colab 环境部署',
          items: [
            { text: '部署总览', link: '/deployment/colab' },
            { text: '在 VS Code 连接 Colab GPU', link: '/deployment/colab/connect-gpu' },
            { text: '挂载 Google Drive', link: '/deployment/colab/mount-drive' },
            { text: '用 SwanLab 记录实验', link: '/deployment/colab/swanlab' },
            { text: '跑通保存和断点续训', link: '/deployment/colab/resume-training' },
            { text: '复现 Go2 对照实验', link: '/deployment/go2study' },
            { text: '接入正式机器人训练', link: '/deployment/colab/robot-training' }
          ]
        }
      ]
    },
    outline: {
      label: '本页目录',
      level: [2, 3]
    },
    docFooter: {
      prev: '上一页',
      next: '下一页'
    },
    search: {
      provider: 'local'
    }
  }
})
