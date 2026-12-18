/**
 * SloQML public API.
 *
 *   - `Document` / node types — declarative UI schema (schema.ts)
 *   * `compile(doc, { provider })` — emit web or mobile TSX (compiler.ts)
 *   - `compileFile(path, provider)` — compile a JSON schema file (cli.ts)
 */

export { compile, type CompileOptions, type CompileResult } from './compiler'
export type {
  Document,
  Node,
  Page,
  Section,
  Row,
  Column,
  Text,
  Button,
  StatusDot,
  StatCard,
  KpiGrid,
  FoldSection,
  Icon,
  Color,
  Size,
  Tone,
  BaseNode,
} from './schema'
export {
  isPage,
  isSection,
  isRow,
  isColumn,
  isText,
  isButton,
  isStatusDot,
  isStatCard,
  isKpiGrid,
  isFoldSection,
  isIcon,
} from './schema'
