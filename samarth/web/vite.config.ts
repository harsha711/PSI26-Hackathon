import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// /api goes to the FastAPI server (server/app.py) when it runs; the app falls back to recorded data when it doesn't
export default defineConfig({
  plugins: [react()],
  server: { proxy: { '/api': `http://localhost:${process.env.API_PORT ?? 8000}` } },   // API_PORT=8001 to pair with a second server
})
