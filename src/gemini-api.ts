import 'dotenv/config'
import { GoogleGenAI } from '@google/genai'
import { cos_sim } from '@huggingface/transformers'

const genAi = new GoogleGenAI({ apiKey: process.env.GOOGLE_GEN_AI_API_KEY })

async function embedWithGoogleAi(...contents: string[]) {
  const result = await genAi.models.embedContent({
    model: 'models/text-embedding-004',
    contents: contents,
  })

  return result.embeddings?.[0].values ?? []
}

;(async () => {
  console.log(
    'Similaridade:',
    cos_sim(
      await embedWithGoogleAi('Olá, tudo bem?'),
      await embedWithGoogleAi('Oi, estou bem e você?')
    )
  )

  console.log(
    'Similaridade:',
    cos_sim(
      await embedWithGoogleAi('Olá, tudo bem?'),
      await embedWithGoogleAi('Oi, eu sou o Tiago')
    )
  )

  console.log(
    'Similaridade:',
    cos_sim(
      await embedWithGoogleAi('Olá, tudo bem?'),
      await embedWithGoogleAi('Eu gosto de jogar videogame')
    )
  )
})()
