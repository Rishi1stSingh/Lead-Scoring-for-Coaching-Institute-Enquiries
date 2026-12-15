import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Dev server on 127.0.0.1:5173. The API URL is read from
// VITE_API_BASE_URL (see .env.example). Default is the local API.
export default defineConfig({
  plugins: [react()],
  server: { host: "127.0.0.1", port: 5173 },
});
