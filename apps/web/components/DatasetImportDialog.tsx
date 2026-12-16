'use client'

import { useEffect, useRef } from 'react'

import { cn, Button } from '@sloughgpt/strui'
import { Input } from '@sloughgpt/strui'
import { Label } from '@sloughgpt/strui'
import { Badge } from '@sloughgpt/strui'
import { Spinner, IconCheck } from '@sloughgpt/strui'
import { Tooltip, TooltipTrigger, TooltipContent } from '@sloughgpt/strui'
import { StatusBanner } from '@/components/composed/StatusBanner'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@sloughgpt/strui'
import { useDatasetImport } from '@/hooks/useDatasetImport'
import type { ImportSource } from '@/lib/dataset-controller'

interface DatasetImportDialogProps {
  open: boolean
  onOpenChange: (open: boolean) => void
  onImportComplete: (datasetId: string) => void
}

interface SourceOption {
  value: ImportSource
  label: string
  description: string
  tip: string
  /** Server-side prerequisite — rendered as a visible note while this source is selected. */
  requirement?: string
}

const SOURCE_OPTIONS: SourceOption[] = [
  {
    value: 'github',
    label: 'GitHub',
    description: 'Clone a repository',
    tip: 'Clones a GitHub repo and imports matching files.',
    requirement: 'git installed on the server.',
  },
  {
    value: 'huggingface',
    label: 'HuggingFace',
    description: 'Download from HF Hub',
    tip: 'Downloads from HuggingFace Hub using the datasets library. Multi-config datasets auto-detect available configs.',
  },
  {
    value: 'isbn',
    label: 'ISBN / Book',
    description: 'Search by title or ISBN',
    tip: 'Searches Open Library for books by title or ISBN, then tries Project Gutenberg for full text extraction.',
  },
  {
    value: 'kaggle',
    label: 'Kaggle',
    description: 'Download from Kaggle',
    tip: 'Downloads a Kaggle dataset by ID.',
    requirement: 'Kaggle CLI installed and authenticated on the server.',
  },
  {
    value: 'csv',
    label: 'CSV',
    description: 'Convert CSV to JSONL records',
    tip: 'Downloads a CSV file from a URL and converts it to JSONL format automatically.',
  },
  {
    value: 'url',
    label: 'URL',
    description: 'Whole content becomes one record',
    tip: 'Downloads content from any URL. The entire content becomes one JSONL record.',
  },
  {
    value: 'local',
    label: 'Folder Path',
    description: 'Folder on this machine',
    tip: 'Imports files from a local folder. Supports .txt, .json, .csv, .pdf (via PyMuPDF), and more.',
  },
]

export function DatasetImportDialog({
  open,
  onOpenChange,
  onImportComplete,
}: DatasetImportDialogProps) {
  const di = useDatasetImport(onImportComplete, onOpenChange)
  const activeOption = SOURCE_OPTIONS.find((o) => o.value === di.source)

  // The source tabs are sticky, so they paint over whatever scrolls beneath
  // them. Switching source reveals a new "Source details" card; if the content
  // is already scrolled, that card can land *behind* the tab bar — mounted, but
  // unreachable. At scrollTop 0 the tabs sit in normal flow and the card is
  // directly below them, so reset on every source change.
  const scrollRef = useRef<HTMLDivElement | null>(null)
  const successRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    if (scrollRef.current) scrollRef.current.scrollTop = 0
  }, [di.source])

  // The success banner renders at the bottom of the scroll area. Scroll it into
  // view so the confirmation is actually seen after an import.
  useEffect(() => {
    if (di.success) successRef.current?.scrollIntoView?.({ block: 'nearest' })
  }, [di.success])

  return (
    <Dialog open={open} onOpenChange={di.handleOpenChange}>
      <DialogContent className="sm:max-w-[600px] max-h-[85vh] flex flex-col">
        <DialogHeader>
          <DialogTitle>Import Dataset</DialogTitle>
          <DialogDescription>Import training data from various sources</DialogDescription>
        </DialogHeader>

        <div
          ref={scrollRef}
          className="space-y-4 overflow-y-auto overflow-x-hidden py-4 flex-1 min-h-0"
        >
          <fieldset className="sticky top-0 z-10 -mx-1 px-1 -mt-4 pt-3 pb-2 mb-1 bg-background">
            <legend className="sr-only">Import source</legend>
            <div className="flex flex-wrap gap-2">
              {SOURCE_OPTIONS.map((option) => {
                const selected = di.source === option.value
                return (
                  <Tooltip key={option.value}>
                    <TooltipTrigger asChild>
                      <Button
                        variant={selected ? 'secondary' : 'outline'}
                        onClick={() => di.selectSource(option.value)}
                        className={cn(
                          'h-auto min-w-0 grow basis-[calc(50%_-_8px)] flex-col items-start whitespace-normal p-3 sm:basis-[calc(25%_-_8px)]',
                          selected ? 'border-primary ring-1 ring-primary/40' : '',
                        )}
                        role="radio"
                        aria-checked={selected}
                        aria-label={`${option.label}: ${option.description}`}
                      >
                        <div className="flex w-full items-start gap-1.5">
                          <div className="min-w-0 flex-1">
                            <div className="font-normal">{option.label}</div>
                            <div className="text-xs text-muted-foreground">
                              {option.description}
                            </div>
                          </div>
                          <IconCheck
                            aria-hidden="true"
                            className={cn(
                              'mt-0.5 h-3.5 w-3.5 shrink-0',
                              selected ? 'text-primary' : 'invisible',
                            )}
                          />
                        </div>
                      </Button>
                    </TooltipTrigger>
                    <TooltipContent side="bottom" variant="muted" className="max-w-64 text-xs">
                      {option.tip}
                    </TooltipContent>
                  </Tooltip>
                )
              })}
            </div>
            {activeOption?.requirement && (
              <p className="mt-2 text-xs leading-relaxed text-muted-foreground">
                <span className="font-medium text-foreground">Requires:</span>{' '}
                {activeOption.requirement}
              </p>
            )}
          </fieldset>

          <section
            aria-label="Source details"
            className="space-y-3 rounded-lg border border-border bg-card p-3"
          >
            <h3 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
              Source details
            </h3>

            {di.source === 'github' && (
              <div className="space-y-3">
                <div>
                  <Label htmlFor="github-search">Search for a repository</Label>
                  <div className="flex gap-2 mt-1">
                    <Input
                      id="github-search"
                      placeholder="e.g. shakespeare dataset, python tutorials"
                      value={di.url}
                      onChange={(e) => {
                        di.setUrl(e.target.value)
                        if (di.selectedRepo) di.setSelectedRepo(null)
                      }}
                      className="flex-1"
                    />
                    <Button
                      type="button"
                      variant="outline"
                      size="sm"
                      onClick={di.handleSearch}
                      disabled={di.searching || !di.url.trim()}
                      aria-busy={di.searching}
                    >
                      {di.searching ? <Spinner className="w-4 h-4" /> : 'Search'}
                    </Button>
                  </div>
                </div>
                {di.selectedRepo && (
                  <div className="flex items-center gap-2 rounded-md bg-primary/5 border border-primary/20 px-3 py-2 text-sm">
                    <IconCheck className="w-4 h-4 text-primary shrink-0" />
                    <div className="min-w-0 flex-1">
                      <span className="font-medium truncate">{di.selectedRepo.full_name}</span>
                      {di.selectedRepo.description && (
                        <span className="text-muted-foreground ml-2 truncate">
                          — {di.selectedRepo.description}
                        </span>
                      )}
                    </div>
                    <span className="text-muted-foreground shrink-0">
                      {di.selectedRepo.stars} ★
                    </span>
                    <Button
                      type="button"
                      variant="ghost"
                      size="sm"
                      className="ml-auto shrink-0 h-6 px-2 text-xs"
                      onClick={() => {
                        di.setSelectedRepo(null)
                        di.setUrl('')
                        di.setName('')
                      }}
                    >
                      Clear
                    </Button>
                  </div>
                )}
              </div>
            )}

            {di.source === 'github' && di.searchResults.length > 0 && (
              <div
                className="max-h-48 overflow-y-auto rounded-md border"
                role="listbox"
                aria-label="Repository search results"
              >
                {di.searchResults.map((repo) => (
                  <Button
                    key={repo.id}
                    variant="ghost"
                    onClick={() => {
                      di.setSelectedRepo(repo)
                      di.setUrl(repo.full_name)
                      di.setName(repo.name)
                      di.setSearchResults([])
                    }}
                    className={cn(
                      'flex w-full items-start justify-between border-b px-3 py-2.5 text-left last:border-b-0',
                      di.selectedRepo?.id === repo.id ? 'bg-primary/10' : '',
                    )}
                  >
                    <div className="min-w-0 flex-1">
                      <div className="font-medium truncate">{repo.full_name}</div>
                      {repo.description && (
                        <div className="text-xs text-muted-foreground mt-0.5 line-clamp-2">
                          {repo.description}
                        </div>
                      )}
                      <div className="flex items-center gap-2 mt-1">
                        {repo.language && (
                          <Badge variant="outline" className="text-xs px-1.5 py-0">
                            {repo.language}
                          </Badge>
                        )}
                        <span className="text-xs text-muted-foreground">{repo.stars} ★</span>
                      </div>
                    </div>
                  </Button>
                ))}
              </div>
            )}

            {di.source === 'github' &&
              !di.searching &&
              di.searchResults.length === 0 &&
              di.url.trim() && (
                <p className="text-xs text-muted-foreground">
                  Type a search term and click Search to find repositories.
                </p>
              )}

            {di.source === 'isbn' && (
              <div className="space-y-3">
                <div>
                  <Label htmlFor="isbn-search">Search by title or ISBN</Label>
                  <div className="flex gap-2 mt-1">
                    <Input
                      id="isbn-search"
                      placeholder="e.g. The Hobbit or 9780547928227"
                      value={di.url}
                      onChange={(e) => {
                        di.setUrl(e.target.value)
                        if (di.selectedBook) di.setSelectedBook(null)
                      }}
                      className="flex-1"
                    />
                    <Button
                      type="button"
                      variant="outline"
                      size="sm"
                      onClick={di.handleSearch}
                      disabled={di.searching || !di.url.trim()}
                      aria-busy={di.searching}
                    >
                      {di.searching ? <Spinner className="w-4 h-4" /> : 'Search'}
                    </Button>
                  </div>
                </div>
                {di.selectedBook && (
                  <div className="flex items-center gap-2 rounded-md bg-primary/5 border border-primary/20 px-3 py-2 text-sm">
                    <IconCheck className="w-4 h-4 text-primary shrink-0" />
                    <span className="font-semibold truncate">{di.selectedBook.title}</span>
                    <span className="text-muted-foreground shrink-0">{di.selectedBook.isbn}</span>
                    <Button
                      type="button"
                      variant="ghost"
                      size="sm"
                      className="ml-auto shrink-0 h-6 px-2 text-xs"
                      onClick={() => {
                        di.setSelectedBook(null)
                        di.setUrl('')
                        di.setName('')
                      }}
                    >
                      Clear
                    </Button>
                  </div>
                )}
              </div>
            )}

            {di.source === 'isbn' && di.bookResults.length > 0 && (
              <div
                className="max-h-48 overflow-y-auto rounded-md border"
                role="listbox"
                aria-label="Book search results"
              >
                {di.bookResults.map((book) => (
                  <Button
                    key={book.key}
                    variant="ghost"
                    onClick={() => {
                      di.setSelectedBook(book)
                      di.setName(book.title)
                      di.setUrl(book.isbn)
                      di.setBookResults([])
                    }}
                    className={cn(
                      'flex w-full items-center justify-between border-b px-3 py-2 text-left last:border-b-0',
                      di.selectedBook?.key === book.key ? 'bg-primary/10' : '',
                    )}
                  >
                    <div className="min-w-0 flex-1">
                      <div className="font-semibold truncate">{book.title}</div>
                      <div className="text-xs text-muted-foreground">
                        {book.author} {book.year && `(${book.year})`}
                      </div>
                    </div>
                    <Badge variant="outline" className="shrink-0 ml-2">
                      {book.isbn}
                    </Badge>
                  </Button>
                ))}
              </div>
            )}

            {di.source === 'isbn' &&
              !di.searching &&
              di.bookResults.length === 0 &&
              di.url.trim() &&
              !di.selectedBook && (
                <p className="text-xs text-muted-foreground">
                  Type a title or ISBN and click Search to find books.
                </p>
              )}

            {di.source === 'huggingface' && (
              <div className="space-y-3">
                <div>
                  <Label htmlFor="hf-id">HuggingFace Dataset ID</Label>
                  <Input
                    id="hf-id"
                    placeholder="username/dataset-name"
                    value={di.datasetId}
                    onChange={(e) => di.setDatasetId(e.target.value)}
                    className="mt-1"
                  />
                  <p className="text-xs text-muted-foreground mt-1">
                    Examples:{' '}
                    <code className="font-mono text-xs">HuggingFaceH4/tinyshakespeare</code>,{' '}
                    <code className="font-mono text-xs">HuggingFaceH4/ultrachat_200k</code>
                  </p>
                </div>
              </div>
            )}

            {di.source === 'kaggle' && (
              <div className="space-y-3">
                <div>
                  <Label htmlFor="kaggle-id">Kaggle Dataset ID</Label>
                  <Input
                    id="kaggle-id"
                    placeholder="username/dataset-name"
                    value={di.kaggleDataset}
                    onChange={(e) => di.setKaggleDataset(e.target.value)}
                    className="mt-1"
                  />
                  <p className="text-xs text-muted-foreground mt-1">
                    Examples: <code className="font-mono text-xs">heptapod/titanic</code>,{' '}
                    <code className="font-mono text-xs">uciml/iris</code>,{' '}
                    <code className="font-mono text-xs">rounakbanik/pokemon</code>
                  </p>
                  <p className="text-xs text-muted-foreground mt-1">
                    Requires Kaggle CLI installed and authenticated (
                    <code className="font-mono text-xs">kaggle config</code>)
                  </p>
                </div>
              </div>
            )}

            {di.source === 'csv' && (
              <div className="space-y-3">
                <div>
                  <Label htmlFor="csv-url">CSV File URL</Label>
                  <Input
                    id="csv-url"
                    placeholder="https://example.com/data.csv"
                    value={di.url}
                    onChange={(e) => di.setUrl(e.target.value)}
                    className="mt-1"
                  />
                </div>
                <p className="text-xs text-muted-foreground">
                  Import CSV file from URL - will be converted to JSONL format
                </p>
              </div>
            )}

            {di.source === 'url' && (
              <div className="space-y-3">
                <div>
                  <Label htmlFor="url-input">URL</Label>
                  <Input
                    id="url-input"
                    placeholder="https://example.com/data.txt"
                    value={di.url}
                    onChange={(e) => di.setUrl(e.target.value)}
                    className="mt-1"
                  />
                </div>
              </div>
            )}

            {di.source === 'local' && (
              <div className="space-y-3">
                <div>
                  <Label htmlFor="local-path">Folder Path</Label>
                  <p className="text-xs text-muted-foreground mb-2">
                    Absolute path to a folder. Matching files will be imported as a dataset.
                  </p>
                  <Input
                    id="local-path"
                    placeholder="/Users/mac/sloughGPT/datasets/my_data"
                    value={di.path}
                    onChange={(e) => {
                      di.setPath(e.target.value)
                      if (!di.name.trim() && e.target.value) {
                        const parts = e.target.value.replace(/\/$/, '').split('/')
                        di.setName(parts[parts.length - 1] || 'dataset')
                      }
                    }}
                    className="mt-1"
                  />
                </div>
              </div>
            )}
          </section>

          <section
            aria-label="Dataset options"
            className="space-y-3 rounded-lg border border-border bg-card p-3"
          >
            <h3 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
              Dataset options
            </h3>

            {(di.source === 'github' || di.source === 'local') && (
              <fieldset>
                <legend className="mb-2 text-sm font-medium text-foreground">
                  File Types (for code repos)
                </legend>
                <div
                  className="flex flex-wrap gap-2"
                  role="group"
                  aria-label="Select file extensions"
                >
                  {['.py', '.js', '.ts', '.md', '.txt', '.json', '.yaml', '.csv', '.pdf'].map(
                    (ext) => {
                      const on = di.extensions.includes(ext)
                      return (
                        <Button
                          key={ext}
                          variant="outline"
                          size="sm"
                          onClick={() => di.toggleExtension(ext)}
                          role="checkbox"
                          aria-checked={on}
                          aria-label={`${ext} file type`}
                          className={cn(
                            'gap-1',
                            on
                              ? 'border-primary/50 bg-primary/10 text-primary hover:bg-primary/15'
                              : '',
                          )}
                        >
                          {on && <IconCheck aria-hidden="true" className="h-3 w-3" />}
                          {ext}
                        </Button>
                      )
                    },
                  )}
                </div>
              </fieldset>
            )}

            <div>
              <Label htmlFor="name">Dataset Name</Label>
              <Input
                id="name"
                placeholder="my-dataset"
                value={di.name}
                onChange={(e) => di.setName(e.target.value)}
                className="mt-1"
              />
            </div>
          </section>

          {di.loading && (
            <div className="flex items-center gap-3 rounded-md border border-border bg-card px-4 py-3 text-sm text-muted-foreground">
              <Spinner className="w-4 h-4" />
              <span>
                {di.source === 'local'
                  ? 'Scanning folder...'
                  : di.source === 'github'
                    ? 'Cloning repository...'
                    : di.source === 'huggingface'
                      ? 'Downloading from HuggingFace...'
                      : 'Importing...'}
              </span>
            </div>
          )}

          {di.error && <StatusBanner variant="error" message={di.error} dismissible={false} />}

          {di.notice && (
            <div
              className="rounded-md bg-muted/50 px-4 py-3 text-sm text-muted-foreground"
              role="status"
              aria-live="polite"
            >
              {di.notice}
            </div>
          )}

          {di.success && (
            <div
              ref={successRef}
              className="rounded-md bg-success/10 px-4 py-3 text-sm text-success"
              role="status"
              aria-live="polite"
            >
              <div className="flex items-center gap-2 font-medium mb-1">
                <IconCheck className="w-4 h-4 shrink-0" />
                {di.success.message}
              </div>
            </div>
          )}
        </div>

        <DialogFooter>
          {di.success ? (
            <Button type="button" onClick={() => di.handleOpenChange(false)}>
              Done
            </Button>
          ) : (
            <>
              {di.loading ? (
                <Button
                  type="button"
                  variant="outline"
                  onClick={() => di.abortRef.current?.abort()}
                >
                  Cancel Import
                </Button>
              ) : (
                <Button type="button" variant="outline" onClick={() => di.handleOpenChange(false)}>
                  Cancel
                </Button>
              )}
              <Button type="button" onClick={di.handleImport} disabled={di.loading}>
                {di.loading ? 'Importing...' : 'Import'}
              </Button>
            </>
          )}
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
