/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["Inter", "ui-sans-serif", "system-ui", "sans-serif"],
        display: ["'Space Grotesk'", "Inter", "ui-sans-serif", "sans-serif"],
        mono: ["'JetBrains Mono'", "ui-monospace", "SFMono-Regular", "monospace"],
      },
      colors: { ink: { 950: "#07080c", 900: "#0c0e14", 850: "#11141c", 800: "#171b25", 700: "#232a38" } },
      keyframes: {
        spotlight: { "0%": { opacity: 0, transform: "translate(-72%, -62%) scale(0.5)" },
                     "100%": { opacity: 1, transform: "translate(-50%,-40%) scale(1)" } },
        shimmer: { from: { backgroundPosition: "0 0" }, to: { backgroundPosition: "-200% 0" } },
      },
      animation: { spotlight: "spotlight 2s ease .25s 1 forwards", shimmer: "shimmer 2.4s linear infinite" },
    },
  },
  plugins: [],
};
