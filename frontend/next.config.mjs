/** @type {import('next').NextConfig} */
const nextConfig = {
  // Let the dev server (hot reload) work when opened at http://127.0.0.1:3000,
  // not only at http://localhost:3000.
  allowedDevOrigins: ['127.0.0.1'],
  images: {
    unoptimized: true,
  },
}

export default nextConfig
