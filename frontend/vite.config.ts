import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// The built files are served by the Python app under /static/app/ (see app/web.py).
export default defineConfig({
  plugins: [react()],
  base: '/static/app/',
  build: {
    outDir: '../src/autotrade/app/static/app',
    emptyOutDir: true,
  },
  server: {
    // `npm run dev` talks to a running app (lab app run) for /api and the old pages
    proxy: {
      '/api': 'http://127.0.0.1:8765',
      '/login': 'http://127.0.0.1:8765',
    },
  },
})
