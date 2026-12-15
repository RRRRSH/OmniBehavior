import fs from 'node:fs/promises'
import path from 'node:path'
import {pathToFileURL} from 'node:url'
import {createRequire} from 'node:module'
const req=createRequire(import.meta.url)
const sharp=req(req.resolve('sharp',{paths:[process.env.RUNTIME_NODE_MODULES]}))
const {FileBlob,PresentationFile}=await import(pathToFileURL(path.join(process.env.RUNTIME_NODE_MODULES,'@oai/artifact-tool/dist/artifact_tool.mjs')).href)
const dir='.cache/v4/',dest='outputs/figures/defense_v4/'
const meta=JSON.parse(await fs.readFile(dir+'meta.json','utf8'))
const p=await PresentationFile.importPptx(await FileBlob.load(dir+'new.pptx'))
const final=process.argv.includes('--figures')
const scale=final?1.5:1
await fs.mkdir(dest,{recursive:true})
const small=[]
for(const [idx,s] of p.slides.items.entries()){
 const num=idx+1, png=await p.export({slide:s,format:'png',scale}),buf=Buffer.from(await png.arrayBuffer())
 const item=sharp(buf)
 await item.clone().resize(840).png().toFile(dir+num+'.png')
 if(final){
 const crop=(left,top,width,height)=>item.clone().extract({left:Math.floor(left*scale),top:Math.floor(top*scale),width:Math.floor(width*scale),height:Math.floor(height*scale)})
 for(const [j,c] of meta[idx].charts.entries())await crop(c.x,c.y,c.w,c.h).png().toFile(dest+`p${String(num).padStart(2,'0')}_${j+1}.png`)
 if(num===12)await crop(93,206,1735,820).png().toFile(dest+'p12_architecture.png')
 if(num===24)await crop(93,219,1735,676).png().toFile(dest+'p24_systems.png')
 if([4,5,9,11,14,16,17,19,20,21,22,26,27].includes(num))await crop(93,216,1735,684).png().toFile(dest+`p${String(num).padStart(2,'0')}_panel.png`)
 }
 small.push({input:await item.clone().resize(400).png().toBuffer(),left:idx%4*410,top:Math.floor(idx/4)*235})
}
await sharp({create:{width:1630,height:Math.ceil(meta.length/4)*235-10,channels:3,background:'#dce4ef'}}).composite(small).png().toFile(dir+'montage.png')
