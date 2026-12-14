import { useCallback, useRef, useState } from 'react'

/** Length of one take. The backend cuts it into 3 s clips (training CLIP_SEC) after silence
 * removal and averages them: 5 s leave enough speech for at least one clip; with 3 s, many
 * takes of allowed speakers ended as "please repeat" / "no speech". */
export const RECORD_SEC = 5
export const RECORD_MS = RECORD_SEC * 1000

function pickMimeType(): string {
  const candidates = [
    'audio/webm;codecs=opus',
    'audio/webm',
    'audio/mp4',
    'audio/ogg;codecs=opus',
  ]
  for (const type of candidates) {
    if (MediaRecorder.isTypeSupported(type)) return type
  }
  return ''
}

function extensionForMime(mime: string): string {
  if (mime.includes('mp4')) return 'mp4'
  if (mime.includes('ogg')) return 'ogg'
  return 'webm'
}

export type Capture = {
  blob: Blob
  filename: string
  durationMs: number
}

export function useMicRecorder() {
  const [error, setError] = useState<string | null>(null)
  const [holding, setHolding] = useState(false)
  const mediaRef = useRef<MediaRecorder | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const chunksRef = useRef<Blob[]>([])
  const mimeRef = useRef('audio/webm')
  const startedAtRef = useRef(0)
  const recordTimerRef = useRef<number | null>(null)
  const startGateRef = useRef<Promise<void> | null>(null)
  const sessionRef = useRef(0)
  const heldRef = useRef(false)
  const captureWaiterRef = useRef<{
    resolve: (value: Capture) => void
    reject: (reason?: unknown) => void
  } | null>(null)

  const clearRecordTimer = () => {
    if (recordTimerRef.current != null) {
      window.clearTimeout(recordTimerRef.current)
      recordTimerRef.current = null
    }
  }

  const releaseTracks = () => {
    streamRef.current?.getTracks().forEach((t) => t.stop())
    streamRef.current = null
  }

  const cleanupRecorder = () => {
    mediaRef.current = null
    clearRecordTimer()
  }

  const failWaiter = (msg: string) => {
    setError(msg)
    captureWaiterRef.current?.reject(new Error(msg))
    captureWaiterRef.current = null
  }

  const start = useCallback(async () => {
    setError(null)
    if (mediaRef.current && mediaRef.current.state === 'recording') return
    if (startGateRef.current) {
      await startGateRef.current
      return
    }

    const session = ++sessionRef.current
    heldRef.current = true

    let unlock: () => void = () => undefined
    startGateRef.current = new Promise<void>((resolve) => {
      unlock = resolve
    })

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        // Raw microphone signal, like the notebook demo (sounddevice) and the training data.
        // Browser processing (automatic gain above all) amplifies a silent room until the
        // backend's absolute voice check (-45 dBFS) takes the noise for speech.
        audio: {
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
          channelCount: 1,
        },
      })

      if (session !== sessionRef.current || !heldRef.current) {
        stream.getTracks().forEach((t) => t.stop())
        cleanupRecorder()
        setHolding(false)
        startGateRef.current = null
        unlock()
        throw new Error('Hold cancelled')
      }

      streamRef.current = stream
      const mime = pickMimeType()
      const recorder = mime
        ? new MediaRecorder(stream, { mimeType: mime })
        : new MediaRecorder(stream)
      mimeRef.current = recorder.mimeType || mime || 'audio/webm'
      mediaRef.current = recorder
      chunksRef.current = []
      startedAtRef.current = Date.now()

      recorder.ondataavailable = (e) => {
        if (e.data.size > 0) chunksRef.current.push(e.data)
      }
      recorder.onerror = () => {
        cleanupRecorder()
        releaseTracks()
        setHolding(false)
        heldRef.current = false
        failWaiter('Microphone recording failed')
      }
      recorder.onstop = () => {
        const elapsed = Date.now() - startedAtRef.current
        const usedMime = mimeRef.current
        const blob = new Blob(chunksRef.current, { type: usedMime })
        cleanupRecorder()
        releaseTracks()
        setHolding(false)

        const waiter = captureWaiterRef.current
        captureWaiterRef.current = null

        // Early release: discard
        if (!heldRef.current && elapsed < RECORD_MS - 50) {
          const msg = 'Keep holding for 3 seconds while you speak'
          setError(msg)
          waiter?.reject(new Error(msg))
          return
        }

        if (blob.size < 100) {
          const msg = 'Recording was empty — try again'
          setError(msg)
          waiter?.reject(new Error(msg))
          heldRef.current = false
          return
        }

        heldRef.current = false
        waiter?.resolve({
          blob,
          filename: `capture.${extensionForMime(usedMime)}`,
          durationMs: elapsed,
        })
      }

      recorder.start(250)
      setHolding(true)

      // Fixed RECORD_SEC window; must still be holding at the end
      recordTimerRef.current = window.setTimeout(() => {
        if (session !== sessionRef.current) return
        if (!heldRef.current) return
        if (mediaRef.current && mediaRef.current.state === 'recording') {
          try {
            mediaRef.current.requestData()
          } catch {
            /* ignore */
          }
          mediaRef.current.stop()
        }
      }, RECORD_MS)
    } catch (e) {
      cleanupRecorder()
      releaseTracks()
      setHolding(false)
      heldRef.current = false
      startGateRef.current = null
      unlock()
      throw e
    }

    startGateRef.current = null
    unlock()
  }, [])

  /** Resolves when the full hold completes successfully. */
  const waitForCapture = useCallback((): Promise<Capture> => {
    return new Promise((resolve, reject) => {
      captureWaiterRef.current = { resolve, reject }
    })
  }, [])

  /** Early release — cancel the in-progress take. */
  const releaseEarly = useCallback(() => {
    if (!heldRef.current) return
    heldRef.current = false
    const recorder = mediaRef.current
    if (recorder && recorder.state === 'recording') {
      try {
        recorder.stop()
      } catch {
        cleanupRecorder()
        releaseTracks()
        setHolding(false)
        failWaiter('Keep holding for 3 seconds while you speak')
      }
    } else {
      // Still opening mic, or already finishing — surface the hold hint if waiting
      if (captureWaiterRef.current) {
        failWaiter('Keep holding for 3 seconds while you speak')
      } else {
        setError('Keep holding for 3 seconds while you speak')
      }
    }
  }, [])

  const cancel = useCallback(() => {
    sessionRef.current += 1
    heldRef.current = false
    captureWaiterRef.current = null
    const recorder = mediaRef.current
    if (recorder && recorder.state === 'recording') {
      recorder.onstop = () => {
        cleanupRecorder()
        releaseTracks()
        setHolding(false)
      }
      try {
        recorder.stop()
      } catch {
        cleanupRecorder()
        releaseTracks()
        setHolding(false)
      }
    } else {
      cleanupRecorder()
      releaseTracks()
      setHolding(false)
    }
  }, [])

  return {
    start,
    waitForCapture,
    releaseEarly,
    cancel,
    holding,
    error,
    setError,
    recordMs: RECORD_MS,
  }
}
