const apiOrigin = process.env.API_ORIGIN || "http://127.0.0.1:8000";

const nextConfig = {
  allowedDevOrigins: ["192.168.1.176", "192.168.1.180"],
  experimental: {
    // The /api rewrite proxy otherwise drops requests after 30 s; a chat turn that stages
    // rasters and runs analysis scripts takes minutes.
    proxyTimeout: 10 * 60 * 1000,
  },
  async rewrites() {
    return [
      {
        source: "/api/:path*",
        destination: `${apiOrigin}/api/:path*`,
      },
    ];
  },
};

export default nextConfig;
