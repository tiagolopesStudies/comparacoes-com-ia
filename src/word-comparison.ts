import { cos_sim, pipeline } from '@huggingface/transformers'

async function embedText(text: string) {
  const embedder = await pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2', {
    dtype: 'q8',
  })

  const result = await embedder(text, {
    pooling: 'mean',
    normalize: true,
  })

  return result.tolist()[0]
}

;(async () => {
  const result1 = await embedText('king')
  const result2 = await embedText('woman')

  console.log(cos_sim(result1, result2))
})()
