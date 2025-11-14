import { cos_sim, pipeline } from '@huggingface/transformers'

async function embedImage(imgSrc: string) {
  const embedder = await pipeline(
    'image-feature-extraction',
    'Xenova/clip-vit-base-patch32',
    {
      dtype: 'q8',
    }
  )

  const result = await embedder(imgSrc, {
    pooling: 'cls',
    normalize: true,
  })

  return result.tolist()[0]
}

;(async () => {
  const catImg =
    'https://chemitec.com.br/wp-content/uploads/2025/04/como-cuidar-de-gatos-filhotes.jpg'
  const catImg2 =
    'https://blog.polipet.com.br/wp-content/uploads/2023/08/AdobeStock_237421026-445x445.jpeg'
  const dog = 'https://doogspet.com/wp-content/uploads/freepik_edit-11-1.jpg'

  const result = await embedImage(catImg)
  const result2 = await embedImage(catImg2)
  const result3 = await embedImage(dog)

  console.log(cos_sim(result, result2))
  console.log(cos_sim(result, result3))
})()
