// PostCSS for strui's own Tailwind processing (Storybook + library builds).
// Mirrors apps/web/postcss.config.cjs so globals.css utilities generate
// identically outside the web app. (.mjs: this package is type=module.)
export default {
  plugins: {
    tailwindcss: {},
    autoprefixer: {},
  },
}
