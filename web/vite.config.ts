import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// The API runs separately (uvicorn on :8000) with CORS allowing this dev origin.
export default defineConfig({
  plugins: [react()],
  server: { port: 5173 },
})
