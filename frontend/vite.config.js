import { defineConfig } from 'vite';

export default defineConfig({
  preview: {
    host: '0.0.0.0',
    port: process.env.PORT ? parseInt(process.env.PORT) : 4173,
    strictPort: false,
    allowedHosts: [
      'major-project-1-nw3i.onrender.com',
      '.onrender.com',
    ],
  },
  server: {
    host: '0.0.0.0',
    allowedHosts: [
      'major-project-1-nw3i.onrender.com',
      '.onrender.com',
    ],
  },
});
