import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: { port: 5173, proxy: { "/api": "http://localhost:8000" } },
  build: {
    // two pages: index.html = demo/report, app.html = analyst review app
    rolldownOptions: { input: { main: "index.html", app: "app.html" } },
  },
});
