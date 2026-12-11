import { useCallback, useRef, useState } from 'react'

const RECORD_MS = 3000

export function useMicRecorder() {
  const [error, setError] = useState<string | null>(null)
  const mediaRef = useRef<MediaRecorder | null>(null)
  const chunksRef = useRef<Blob[]>([])

  const record = useCallback(async (ms = RECORD_MS): Promise<Blob> => {
    setError(null)
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
    const mime = MediaRecorder.isTypeSupported('audio/webm;codecs=opus')
      ? 'audio/webm;codecs=opus'
      : 'audio/webm'
    const recorder = new MediaRecorder(stream, { mimeType: mime })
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
        const blob = new Blob(chunksRef.current, { type: mime })
        resolve(blob)
      }
      recorder.start()
      window.setTimeout(() => {
        if (recorder.state !== 'inactive') recorder.stop()
      }, ms)
    })
  }, [])

  return { record, error, setError }
}
