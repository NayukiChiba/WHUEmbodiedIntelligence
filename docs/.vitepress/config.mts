import { defineConfig } from 'vitepress'

export default defineConfig({
  title: 'Templates',
  description: 'Python 3.12 项目模板',
  lang: 'zh-CN',
  base: process.env.DOCS_BASE || '/',
  themeConfig: {
    nav: [
      { text: '首页', link: '/' },
      { text: '具身智能大作业', link: '/requirements/', activeMatch: '^/requirements/' }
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
