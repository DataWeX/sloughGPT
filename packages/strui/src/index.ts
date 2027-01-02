// UI Library — our custom components from apps/web/components/ui
// Combined with @sloughgpt/strui composed + AI components

// Core utilities
export { cn } from './lib/cn'

// Versioning system
export {
  STRUI_VERSION,
  FEATURE_VERSIONS,
  VERSION_STATES,
  getComponentFeature,
  listFeatures,
  getVersionState,
  compareFeatureVersions,
  summarizeVersionState,
  type FeatureVersion,
  type FeatureName,
  type VersionState,
  type VersionAlignment,
  type VersionStateSummary,
  type VersionTransition,
  type VersionTransitionKind,
} from './versions'

// Button
export { Button, buttonVariants, type ButtonProps } from './components/ui/button'

// Badge
export { Badge, badgeVariants, type BadgeProps } from './components/ui/badge'

// Card
export {
  Card,
  CardHeader,
  CardTitle,
  CardContent,
  CardFooter,
  CardDescription,
  cardVariants,
} from './components/ui/card'

// ActionCard — card with title + actions header (exported from composed)

// Input
export { Input, inputFieldClassName, type InputProps } from './components/ui/input'

// SearchInput (from our input.tsx — overrides composed/search-input)
export { SearchInput, type SearchInputProps } from './components/ui/input'
export { PasswordField, type PasswordFieldProps } from './components/ui/password-field'
export { NumberField, type NumberFieldProps } from './components/ui/number-field'

// Textarea
export { Textarea, type TextareaProps } from './components/ui/textarea'

// Label
export { Label } from './components/ui/label'

// Switch
export { Switch } from './components/ui/switch'

// Separator
export { Separator, type SeparatorProps } from './components/ui/separator'

// Checkbox
export { Checkbox, type CheckboxProps } from './components/ui/checkbox'

// Radio
export { Radio, type RadioProps } from './components/ui/radio'
export { RadioGroup, type RadioGroupProps } from './components/ui/radio-group'

// Progress
export { Progress, type ProgressProps } from './components/ui/progress'

// Select
export {
  Select,
  SelectGroup,
  SelectValue,
  SelectTrigger,
  SelectContent,
  SelectItem,
  SelectSeparator,
} from './components/ui/select'

// Tabs
export { Tabs, TabsList, TabsTrigger, TabsContent } from './components/ui/tabs'

// Toggle Group
export { ToggleGroup, ToggleGroupItem } from './components/ui/toggle-group'

// Slider
export { Slider, RangeSlider } from './components/ui/slider'

// Dialog
export {
  Dialog,
  DialogPortal,
  DialogOverlay,
  DialogTrigger,
  DialogContent,
  DialogHeader,
  DialogFooter,
  DialogTitle,
  DialogDescription,
  DialogClose,
} from './components/ui/dialog'

// Alert Dialog
export {
  AlertDialog,
  AlertDialogPortal,
  AlertDialogOverlay,
  AlertDialogTrigger,
  AlertDialogContent,
  AlertDialogHeader,
  AlertDialogFooter,
  AlertDialogTitle,
  AlertDialogDescription,
  AlertDialogAction,
  AlertDialogCancel,
} from './components/ui/alert-dialog'

// Dropdown Menu
export {
  DropdownMenu,
  DropdownMenuTrigger,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuCheckboxItem,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuSub,
  DropdownMenuSubTrigger,
  DropdownMenuSubContent,
  DropdownMenuGroup,
} from './components/ui/dropdown-menu'

// Collapsible
export { Collapsible, CollapsibleTrigger, CollapsibleContent } from './components/ui/collapsible'

// Toast + hook
export {
  ToastProvider,
  ToastViewport,
  Toast,
  ToastTitle,
  ToastDescription,
  ToastClose,
  ToastAction,
  useToast,
  type ToastOptions,
  type ToastVariant,
} from './components/ui/toast'

// Tooltip
export { Tooltip, TooltipTrigger, TooltipContent, SimpleTooltip } from './components/ui/tooltip'

// Popover
export {
  Popover,
  PopoverTrigger,
  PopoverContent,
  PopoverClose,
  PopoverAnchor,
} from './components/ui/popover'

// Display components
export { StatCard } from './components/ui/stat-card'
export { KpiGrid } from './components/ui/kpi-grid'
export { ListRow, ListRowIcon, ListRowLabel, ListRowValue, ListRowAction, type ListRowProps, type ListRowSlotProps } from './components/ui/list-row'
export { Stack, type StackProps } from './components/ui/stack'
export { Row, type RowProps } from './components/ui/row'
export { Region, RegionHeader, RegionBody, RegionFooter, type RegionProps, type RegionSlotProps } from './components/ui/region'
export { StatusRow, StatusRowLabel, StatusRowValue, StatusRowIcon, type StatusRowProps, type StatusRowSlotProps } from './components/ui/status-row'
export { Section, SectionTitle, SectionDescription, SectionBody, SectionFooter, type SectionProps, type SectionSlotProps } from './components/ui/section'
export { ListSection, type ListSectionProps } from './components/ui/list-section'
export { EmptyCard } from './components/ui/empty-card'
export { Skeleton } from './components/ui/skeleton'
export { LoadingDots } from './components/ui/loading-dots'

// Specialized components
export { Avatar, AvatarGroup } from './components/ui/avatar'
export { Spinner } from './components/ui/spinner'
export { Divider } from './components/ui/divider'
export { Descriptions, DescriptionsItem, DescriptionsLabel, DescriptionsContent, type DescriptionsProps, type DescriptionsSlotProps } from './components/ui/descriptions'
export { CardDeck, type CardDeckProps } from './components/ui/card-deck'
export { SearchField } from './components/ui/search-field'
export { Pagination } from './components/ui/pagination'
export { EmptyState, EmptyStateIcon, EmptyStateTitle, EmptyStateDescription, EmptyStateAction, type EmptyStateProps, type EmptyStateSlotProps } from './components/ui/empty-state'
export { Form, Field, FormDescription, FormError, FormActions, type FormProps, type FormSlotProps } from './components/ui/form'

// Tags
export { Chip, Chips, TagInput } from './components/ui/tags'

// Icons (50+ from our components/ui/icons)
export {
  IconSearch,
  IconPlus,
  IconChevronLeft,
  IconChevronDown,
  IconChevronRight,
  IconChevronUp,
  IconMenu,
  IconX,
  IconCheck,
  IconChat,
  IconStar,
  IconPin,
  IconSmile,
  IconClock,
  IconSettings,
  IconCopy,
  IconRefresh,
  IconTrash,
  IconEdit,
  IconMessage,
  IconSend,
  IconUser,
  IconHome,
  IconCog,
  IconFolder,
  IconDocument,
  IconDownload,
  IconUpload,
  IconExternalLink,
  IconModel,
  IconModels,
  IconBrain,
  IconHeart,
  IconThumbUp,
  IconThumbDown,
  IconInfo,
  IconAlert,
  IconCheckCircle,
  IconError,
  IconEye,
  IconFilter,
  IconSort,
  IconMore,
  IconMoon,
  IconSun,
  IconActivity,
  IconCompare,
  IconTraining,
  IconBenchmark,
  IconTokenizer,
  IconExport,
  IconLabs,
  IconAgents,
  IconLogin,
  IconVision,
  IconFile,
  IconChangelog,
  IconPlay,
  IconMapPin,
  IconBolt,
  IconChart,
  IconDot,
  IconDotOutline,
  IconSparkle,
  IconCode,
  IconBeaker,
  IconBookmark,
  IconSpeaker,
  IconMic,
  IconMicFilled,
  IconStop,
  IconImage,
  IconGrid,
  IconCloudOff,
  IconRewrite,
  IconExplain,
  IconTranslate,
  AudioWaveform,
  LossCurve,
} from './components/ui/icons'

// Error store + panel
export { ErrorPanel } from './components/ui/error-panel'
export { useErrorStore, type AppError, type ErrorSeverity } from './lib/error-store'

// === Composed components (non-overlapping with our UI) ===
export { PageHeader, type PageHeaderProps } from './components/composed/page-header'
export { PageSection, type PageSectionProps } from './components/composed/page-section'
export { PageKicker, type PageKickerProps, type PageKickerSize, type PageKickerTone } from './components/composed/page-kicker'
export { PageActions, type PageActionsProps, type PageActionsSlotProps, PageActionsPrimary, PageActionsSecondary, PageActionsTrailing } from './components/composed/page-actions'
export { AppShell, type AppShellProps } from './components/composed/app-shell'
export {
  NavRail,
  NavRailLink,
  type NavRailProps,
  type NavRailLinkProps,
} from './components/composed/nav-rail'
export { FormField, type FormFieldProps } from './components/composed/form-field'
export { SettingsRow, type SettingsRowProps } from './components/composed/settings-row'
export {
  InlineBanner,
  bannerVariants,
  type InlineBannerProps,
} from './components/composed/inline-banner'
export { Toolbar, type ToolbarProps } from './components/composed/toolbar'
export { CopyButton, type CopyButtonProps } from './components/composed/copy-button'
export {
  KeyValueList,
  type KeyValueListProps,
  type KeyValueItem,
} from './components/composed/key-value-list'
export { ProgressBar, type ProgressBarProps } from './components/composed/progress-bar'
export { StepIndicator, type StepIndicatorProps } from './components/composed/step-indicator'
export { SectionHeader, type SectionHeaderProps } from './components/composed/section-header'
export { SectionLabel, type SectionLabelProps } from './components/composed/section-label'
export { PageContainer, type PageContainerProps, type PageContainerMaxWidth } from './components/composed/page-container'
export { ScrollPanel, type ScrollPanelProps } from './components/composed/scroll-panel'
export {
  StatusDot,
  STATUS_DOT_TONE_CLASSES,
  type StatusDotProps,
  type StatusDotTone,
} from './components/composed/status-dot'
export { StatusBanner, type StatusBannerProps, type StatusBannerVariant } from './components/composed/status-banner'
export { StatusBadge, type StatusBadgeProps } from './components/composed/status-badge'
export {
  ModelStatusPill,
  type ModelStatusProps,
  type ModelStatus,
} from './components/composed/model-status'
export { FoldSection, type FoldSectionProps } from './components/composed/fold-section'
export { Timeline, type TimelineProps, type TimelineItem } from './components/composed/timeline'
export {
  Breadcrumbs,
  type BreadcrumbsProps,
  type BreadcrumbItem,
} from './components/composed/breadcrumbs'
export { Kbd, type KbdProps } from './components/composed/kbd'
export {
  ThemeColorPicker,
  ThemeSwatch,
  ColorInput,
  DEFAULT_THEME_SWATCHES,
  type ThemeSwatch as ThemeSwatchType,
  type ThemeColorPickerProps,
} from './components/composed/theme-color-picker'
export {
  VersionInspector,
  type VersionInspectorProps,
  type FeatureVersionEntry,
} from './components/composed/version-inspector'
export { ActionCard, type ActionCardProps } from './components/composed/action-card'
export {
  InsightsCard,
  type InsightsCardProps,
  type InsightsCardDetail,
} from './components/composed/insights-card'
export { MetricsCard, type MetricsCardProps } from './components/composed/metrics-card'
export { ChipGroup, type ChipGroupProps } from './components/composed/chip-group'

// === AI components (non-overlapping) ===
export { MessageBubble, type MessageBubbleProps } from './components/ai/message-bubble'
export { ChatThread, type ChatThreadProps } from './components/ai/chat-thread'
export { PromptComposer, type PromptComposerProps } from './components/ai/prompt-composer'
export { TypingIndicator, type TypingIndicatorProps } from './components/ai/typing-indicator'
export {
  ToolCallCard,
  type ToolCallCardProps,
  type ToolCallState,
} from './components/ai/tool-call-card'
export { CodeSnippet, type CodeSnippetProps } from './components/ai/code-snippet'
export { TokenMeter, type TokenMeterProps } from './components/ai/token-meter'
export { ChatLayout, type ChatLayoutProps } from './components/ai/chat-layout'
export { ModelPicker, type ModelPickerProps, type ModelOption } from './components/ai/model-picker'
export { Citation, type CitationProps } from './components/ai/citation'
export { ReasoningPanel, type ReasoningPanelProps } from './components/ai/reasoning-panel'
export { AttachmentChip, type AttachmentChipProps } from './components/ai/attachment-chip'
export { SourceList, type SourceListProps, type SourceItem } from './components/ai/source-list'
export {
  StreamingAssistantPlaceholder,
  type StreamingAssistantPlaceholderProps,
} from './components/ai/streaming-assistant-placeholder'
export { JobStatus, type JobStatusProps, type JobStatusState } from './components/ai/job-status'
