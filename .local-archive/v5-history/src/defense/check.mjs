import fs from 'node:fs/promises'
import path from 'node:path'
import {pathToFileURL} from 'node:url'
const tools=path.join(process.env.SKILL_DIR,'container_tools')
const {finalizePresentation}=await import(pathToFileURL(path.join(tools,'artifact_tool_utils.mjs')).href)
const meta=JSON.parse(await fs.readFile('.cache/v4/meta.json','utf8'))
const list=test=>meta.map((o,i)=>test(o)?i+1:0).filter(Boolean)
const charts=list(o=>o.charts.length),tables=list(o=>o.tables)
const name=process.argv[2]||'OmniBehavior_BUPT_v4_1.pptx'
try {
await finalizePresentation({workspaceDir:process.cwd(),candidatePath:path.resolve('.cache/v4/new.pptx'),finalPath:path.resolve('outputs',name),pythonExecutable:process.env.RUNTIME_PYTHON,integrityValidatorPath:path.join(tools,'inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(tools,'inspect_presentation_layout_geometry.py'),layoutArgs:['--expected-slide-size-emu','18288000,10287000','--validate-bullet-geometry',...tables.flatMap(i=>['--require-native-table-slide',String(i)])],sourceTemplatePath:process.env.TEMPLATE,requireExactTemplateDimensions:true,requiredTemplateReferenceSlides:[1,2,3,7],minimumTemplateCoverageRatio:1,requiredNativeChartOwnerSlides:charts,requiredEmbeddedWorkbookChartOwnerSlides:charts,requiredNativeTableOwnerSlides:tables,fontPolicy:{basis:'user_request',requestQuote:'要按照这个ppt作为模板来完成我们的任务。',families:['微软雅黑','黑体']},verifyArtifactToolImport:true,receiptPath:path.resolve('.cache/v4/receipt_'+name+'.json')})
console.log('Saved',name)
}catch(e){console.log(e.message.slice(0,400));console.log(JSON.stringify(e.report||e.stderr||e.stack).slice(0,1800));process.exitCode=1}
