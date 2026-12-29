import { defineConfig } from 'vite';

// 项目站部署在 https://<user>.github.io/MagicAIHouse/，使用相对 base 以兼容子路径。
export default defineConfig({
  base: './',
  build: {
    outDir: 'dist',
    assetsInlineLimit: 0,
    chunkSizeWarningLimit: 1500,
  },
});
