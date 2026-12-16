import path from 'node:path'

import { defineConfig } from 'vite'

/**
 * Library build for @sloughgpt/strui.
 *
 * Emits ES modules to dist/ mirroring src/ (preserveModules), so the
 * package subpath exports map 1:1 onto built files. Workspace dev
 * consumers resolve the `development` export condition to src/ (fast,
 * no rebuild per component edit); production consumers resolve dist/.
 * Type declarations are emitted separately by tsc (tsconfig.build.json).
 */
export default defineConfig({
  resolve: {
    alias: {
      '@': path.resolve(__dirname, './src'),
    },
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    sourcemap: true,
    lib: {
      entry: {
        index: path.resolve(__dirname, 'src/index.ts'),
        composed: path.resolve(__dirname, 'src/components/composed/index.ts'),
        ai: path.resolve(__dirname, 'src/components/ai/index.ts'),
        // Own entry so the ./lib/cn subpath export has a stable dist file
        // (as a shared module it would otherwise be hash-chunked).
        'lib/cn': path.resolve(__dirname, 'src/lib/cn.ts'),
      },
      formats: ['es'],
    },
    rollupOptions: {
      external: [
        /^react($|\/)/,
        /^react-dom($|\/)/,
        'clsx',
        'tailwind-merge',
        'class-variance-authority',
        /^zustand($|\/)/,
      ],
      preserveModules: true,
      preserveModulesRoot: 'src',
      output: {
        exports: 'named',
      },
    },
  },
})
