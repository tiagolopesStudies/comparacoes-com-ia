import { pipeline } from '@huggingface/transformers'

;(async () => {
  const embedder = await pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2', {
    dtype: 'q8',
  })

  const result = await embedder('Hello! How are you?')
  console.log(result)
})()
