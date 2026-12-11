import { useCallback, useRef, useState } from 'react'

const RECORD_MS = 3000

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

export function useMicRecorder() {
  const [error, setError] = useState<string | null>(null)
  const mediaRef = useRef<MediaRecorder | null>(null)
  const chunksRef = useRef<Blob[]>([])

  const record = useCallback(async (ms = RECORD_MS): Promise<{ blob: Blob; filename: string }> => {
    setError(null)
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
    const mime = pickMimeType()
    const recorder = mime
      ? new MediaRecorder(stream, { mimeType: mime })
      : new MediaRecorder(stream)
    const usedMime = recorder.mimeType || mime || 'audio/webm'
    mediaRef.current = recorder
    chunksRef.current = []

    return new Promise((resolve, reject) => {
      recorder.ondataavailable = (e) => {
        if (e.data.size > 0) chunksRef.current.push(e.data)
      }
      recorder.onerror = () => {
        stream.getTracks().forEach((t) => t.stop())
        const msg = 'Microphone recording failed'
        setError(msg)
        reject(new Error(msg))
      }
      recorder.onstop = () => {
        stream.getTracks().forEach((t) => t.stop())
        const blob = new Blob(chunksRef.current, { type: usedMime })
        if (blob.size < 100) {
          const msg = 'Recording was empty — try again'
          setError(msg)
          reject(new Error(msg))
          return
        }
        resolve({ blob, filename: `capture.${extensionForMime(usedMime)}` })
      }
      // timeslice keeps a valid webm container as chunks arrive
      recorder.start(250)
      window.setTimeout(() => {
        if (recorder.state !== 'inactive') {
          try {
            recorder.requestData()
          } catch {
            /* older browsers */
          }
          recorder.stop()
        }
      }, ms)
    })
  }, [])

  return { record, error, setError }
}
