import { beforeEach, describe, expect, it, vi } from 'vitest'

const { chatDBMock, controllerMock } = vi.hoisted(() => {
  const chatDBMock = {
    getKV: vi.fn().mockResolvedValue(undefined),
    setKV: vi.fn().mockResolvedValue(undefined),
    deleteKV: vi.fn().mockResolvedValue(undefined),
  }
  const controllerMock = {
    getAll: vi.fn(),
    updateGeneration: vi.fn().mockResolvedValue({}),
    updateTraining: vi.fn().mockResolvedValue({}),
  }
  return { chatDBMock, controllerMock }
})

vi.mock('@/lib/db', () => ({ chatDB: chatDBMock }))
vi.mock('@/lib/settings-controller', () => ({ settingsController: controllerMock }))

import { useAppStore, DEFAULT_SETTINGS, syncWithBackend } from './store'

beforeEach(() => {
  useAppStore.setState({ settings: DEFAULT_SETTINGS })
  controllerMock.getAll.mockReset()
  controllerMock.updateGeneration.mockClear()
  controllerMock.updateTraining.mockClear()
})

describe('training settings sync (panel is the mainstay)', () => {
  it('hydrates training fields from the backend on boot', async () => {
    controllerMock.getAll.mockResolvedValue({
      generation: { temperature: 0.3 },
      training: {
        preferred_model: 'slo-1.6b',
        preferred_method: 'lora',
        max_checkpoints: 4,
        auto_train: true,
        auto_train_quality_threshold: 0.65,
        enable_tracking: false,
      },
    })

    await syncWithBackend()

    const { settings } = useAppStore.getState()
    expect(settings.trainingPreferredModel).toBe('slo-1.6b')
    expect(settings.trainingPreferredMethod).toBe('lora')
    expect(settings.trainingMaxCheckpoints).toBe(4)
    expect(settings.trainingAutoTrain).toBe(true)
    // The panel's "Auto-train threshold" is the 0-1 data-quality floor.
    expect(settings.trainingAutoTrainThreshold).toBe(0.65)
    expect(settings.trainingEnableTracking).toBe(false)
  })

  it('keeps local training values when the backend omits them', async () => {
    controllerMock.getAll.mockResolvedValue({ generation: {} })
    await syncWithBackend()
    const { settings } = useAppStore.getState()
    expect(settings.trainingAutoTrainThreshold).toBe(DEFAULT_SETTINGS.trainingAutoTrainThreshold)
    expect(settings.trainingAutoTrain).toBe(DEFAULT_SETTINGS.trainingAutoTrain)
  })

  it('pushes a quality-threshold edit to PATCH /settings/training', async () => {
    useAppStore.getState().updateSettings({ trainingAutoTrainThreshold: 0.9 })
    expect(controllerMock.updateTraining).toHaveBeenCalledWith({
      auto_train_quality_threshold: 0.9,
    })
    expect(controllerMock.updateGeneration).not.toHaveBeenCalled()
  })

  it('pushes the auto-train toggle and checkpoint cap to the backend', async () => {
    useAppStore.getState().updateSettings({ trainingAutoTrain: true, trainingMaxCheckpoints: 3 })
    expect(controllerMock.updateTraining).toHaveBeenCalledWith({
      auto_train: true,
      max_checkpoints: 3,
    })
  })

  it('still routes generation edits to PATCH /settings/generation', async () => {
    useAppStore.getState().updateSettings({ defaultTemp: 0.4 })
    expect(controllerMock.updateGeneration).toHaveBeenCalledWith({ temperature: 0.4 })
    expect(controllerMock.updateTraining).not.toHaveBeenCalled()
  })
})
