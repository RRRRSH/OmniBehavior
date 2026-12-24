import path from 'node:path'
import {pathToFileURL} from 'node:url'
import fs from 'node:fs/promises'
const local = f => import(pathToFileURL(f).href)
const {Presentation, PresentationFile} = await local(path.join(process.env.RUNTIME_NODE_MODULES,'@oai/artifact-tool/dist/artifact_tool.mjs'))
const {makeSpeakerNotesParagraphs,applyPresentationChartFont}=await local(path.join(process.env.SKILL_DIR,'container_tools/artifact_tool_utils.mjs'))
const dir='.cache/v4/'
await fs.mkdir(dir,{recursive:true})
const results=async n=>JSON.parse(await fs.readFile('outputs/results/'+n+'.json','utf8'))
const eda=await results('../eda/analysis'), audit=await results('robustness_audit'), gates=(await results('mmoe_gate_analysis')).expert_masking.mask_one_expert
const r=audit.refit_comparison_metrics, no=(await results('no_popularity_sensitivity')).models
const base=(await results('traditional/metrics')).models, compare=await results('traditional/hybrid_vs_recent')
const cold=(await results('cold_start_transfer')).tiers, llm=(await results('llm_benchmark_combined')).unified_models
const fmt=(x,n=4)=>Number(x).toFixed(n), pc=x=>fmt(x*100,1)+'%', pct=x=>Number(fmt(x,4))
const metrics=['eng_within_user_auc','deep_within_user_auc','rel_nmae']
const values=(m,n=4)=>metrics.map(k=>fmt(m[k],n))
const labels=['互动 AUC','深看 AUC','时长 NMAE']
const blue='#2A4ADF', navy='#163778', grey='#506480', ink='#1D304B', pale='#EDF3FC', teal='#007D77', mint='#E1F4F1',white='#FFFFFF',sky='#458CE0',gold='#C45F22'
const groups=['数据分析与问题提出','多时间尺度多任务模型','模型有效性验证','对比实验与研究结论']
const study=(await results('validation_v4/evaluation')).sections
const source4='补充验证报告 outputs/results/validation_v4/report.md，三种子集成与用户级配对区间。'
const pos=(left,top,width,height)=>({left,top,width,height})
const p=Presentation.create({slideSize:{width:1920,height:1080}})
const meta=[]
let s,chapter=0,entry
function slide(title,note,source,role='body'){
  s=p.slides.add(); entry={role,chapter,title,note,source,charts:[],tables:0};meta.push(entry)
  s.speakerNotes.text=makeSpeakerNotesParagraphs({cues:[note],sources:[source]})
}
function divider(id,cue){chapter=id;slide(groups[id-1],cue,'OmniBehavior 课程研究，'+groups[id-1],'divider')}
const style=(size,color=ink,bold=false,alignment='center')=>({typeface:'微软雅黑',fontSize:size+'pt',bold,color,alignment,verticalAlignment:'middle',wrap:'square',insets:{left:9,top:1,right:9,bottom:1}})
function box(x,y,w,h,t,size=23,bg='none',color=ink,bold=false,align='center',shape='rect',name){
 const obj=s.shapes.add({name:name||t.slice(0,32)||'流程方向',geometry:shape,position:pos(x,y,w,h),fill:bg,line:{style:'solid',width:0,fill:'none'}})
 if(t){obj.text=t;obj.text.style=style(size,color,bold,align)}
 return obj
}
function heading(x,y,w,t){box(x,y,w,62,t,26,blue,white,true,'center','rect','Panel heading')}
function footer(t,sz=23){box(100,914,1720,87,t,sz,pale,navy,true)}
function lineText(x,y,w,h,t,sz=22,c=ink,b=false){box(x,y,w,h,t,sz,'none',c,b,'left')}
function detail(x,y,w,h,t,v){box(x,y,7,h,'',18,sky);lineText(x+22,y,w-26,52,t,24,blue,true);lineText(x+22,y+54,w-30,h-56,v,22)}
function arrow(x,y,w=34,h=34,direction='downArrow',c=sky){box(x,y,w,h,'',18,c,ink,false,'center',direction)}
function table(x,y,widths,h,rows,sz=21,highlight=-1,alignRight=false){
 const ob=s.tables.add({left:x,top:y,width:widths.reduce((a,b)=>a+b,0),height:h,columnWidths:widths,rows:rows.length,columns:widths.length,values:rows})
 ob.borders.assign({style:'solid',width:2,fill:white});entry.tables++
 rows.forEach((row,i)=>row.forEach((v,j)=>{const cell=ob.getCell(i,j);cell.fill=i===0?sky:i===highlight?'#DCE9FF':i%2?pale:'#F6F9FD';cell.text.style={...style(sz,i===0?white:i===highlight?navy:ink,!i||i===highlight,alignRight&&j?'right':'center'),insets:{left:10,right:10,top:5,bottom:5}}}))
}
function chart(x,y,w,h,cats,series,opts={}){
 const {type='bar',min=0,max=1,format='0.0000',ticks='0.0',highlight,legend=series.length>1,data=true,sz=17,axis=17}=opts
 const st={typeface:'微软雅黑',color:ink,fontSize:axis+'pt'}
 const ch=s.charts.add(type,{position:pos(x,y,w,h),categories:cats,series:series.map(([name,values,c],j)=>({name,values,fill:c||[blue,teal,gold][j],valuesFormatCode:format,
 ...(type==='line'?{line:{style:'solid',width:4,fill:c||[blue,teal,gold][j]},marker:{symbol:'circle',size:9}}:{})})),
 barOptions:{direction:'column',grouping:'clustered',gapWidth:65},hasLegend:legend,legend:{position:'bottom',textStyle:st},
 dataLabels:{showValue:data,showSeriesName:false,showCategoryName:false,showLegendKey:false,showPercent:false,showBubbleSize:false,numberFormatCode:format,numberFormatSourceLinked:false,position:type==='line'?'top':'outEnd',textStyle:{...st,fontSize:sz+'pt',bold:true}},
 xAxis:{textStyle:st,tickLabelPosition:'low'},yAxis:{min,max,numberFormatCode:ticks,textStyle:st,majorGridlines:{width:1,style:'solid',fill:'#D8E2F2'}}})
 if(highlight)ch.series.getItemAt(0).apply({name:series[0][0],points:highlight.map((fill,idx)=>({idx,fill}))})
 applyPresentationChartFont(ch,{fontFamily:'微软雅黑'})
 entry.charts.push({x,y,w,h,cats,series,format,highlight})
}
const chaptersource='OmniBehavior 项目实验总报告，研究范围与任务定义'
slide('基于多时间尺度行为特征的\n短视频用户多维反馈预测研究','推荐系统已给出候选视频，我们预测用户对它的反馈。一个人刚连续看完几条视频，下一条也会看很久吗？如果他看完却没有点赞，我们又该怎样衡量这次观看？我们从快手的连续记录出发，分别预测互动、停留和相对观看时长。',chaptersource,'cover')
slide('目录','先从日志中找出值得建模的规律，再把这些规律对应到模型的各个分支。第三章逐项验证设计，第四章比较完整方案，并讨论什么时候可以简化模型。',chaptersource,'agenda')
divider(1,'本次研究针对推荐系统已给出的候选视频，预测用户的后续反馈，不负责从视频库召回选片。我们先看原始日志的整体结构与分类处理方式，再看历史记录与下一条反馈的关系。')
slide('91 天内，六类场景共记录 211.95 万条事件','数据来自快手 OmniBehavior 中文日志，覆盖 2025 年 9 月至 11 月共 91 天、200 名用户，其中 187 人留下了视频记录。单条短视频记录同时包含中文文本、属性热度和当次反馈，其他五类场景记录用户的跨场景活动背景。短视频数据连续，直播存在连续 9 天断档，因此主任务选择短视频。200 名独立用户适合观察同一人的高频变化，但外推到全平台仍受用户规模限制。','outputs/eda/analysis.json，schema.events 和 schema.users。直播断档见实验报告第一节。')
heading(100,222,1720,'单用户多源日志整体结构（200 人 · 91 天 · 2,119,502 条事件）')
for(const x of [262,832,1517])arrow(x,288,26,24)
box(100,316,350,56,'一、用户静态画像',21,navy,white,true)
box(100,382,350,114,'人口与基础属性\n性别、年龄、常驻地',19,pale,ink)
box(100,506,350,114,'账号与活跃特征\n活跃度、粉丝与关注等',19,pale,ink)
box(100,630,350,122,'共 21 维静态字段\n跨 91 天固定挂载',19,mint,teal,true)
box(100,764,350,130,'200 名独立用户\n187 人含短视频记录',20,pale,blue,true)
box(470,316,750,56,'二、短视频曝光流（194.53 万条，占 91.8%）',21,blue,white,true)
lineText(470,378,750,44,'单条短视频事件内部包含三类字段：',20,navy,true)
box(470,428,195,138,'1. 内容文本\n非结构化中文',19,sky,white,true)
box(673,428,547,138,'视频标题（Caption）+ 画面字幕（OCR）\n+ 语音转写（ASR）\n用于中文语义编码与兴趣匹配',19,pale,ink,false,'left')
box(470,578,195,138,'2. 属性与热度\n结构化数值',19,sky,white,true)
box(673,578,547,138,'视频片长、退出时间戳与作者信息\n历史曝光、点赞、评论、完播等热度快照',19,pale,ink,false,'left')
box(470,728,195,166,'3. 当次反馈\n预测目标来源',19,teal,white,true)
box(673,728,547,166,'播放秒数（判定 ≥10 秒深看与相对时长）\n6 类显式互动：点赞、评论、分享、\n关注、收藏、下载（负反馈进历史）',19,mint,ink,false,'left')
box(1240,316,580,56,'三、五类辅助跨场景（17.42 万条）',21,teal,white,true)
const auxSchema=[['直播间','直播间','标题、类别｜观看与购物车'],['商城购物','商城购物','商品名、价格｜加购与支付'],['搜索行为','搜索行为','查询词、类别｜曝光与点击'],['广告推荐','广告推荐','行业、内容｜转化与激活'],['电商客服','电商客服对话','商品、工单｜对话与支付']]
table(1240,382,[146,120,314],418,[['场景','记录数','核心信息与反馈'],...auxSchema.map(([label,key,desc])=>[label,eda.schema.events[key].toLocaleString('en-US'),desc])],16)
box(1240,812,580,82,'直播存在 9 天断档，故以短视频为主任务；\n跨场景事件作为用户历史背景特征输入',18,pale,navy,true)
footer('数据来自 OmniBehavior 中文日志（2025/9/1–11/30）。先看清每条事件内的多源信息，再按类别预处理。',22)
slide('不同类别的信息如何预处理并构建预测样本？','围绕刚才展示的四类信息，我们按类别分别处理，同时严格区分输入 X 与预测目标 Y。中文文本拼接标题、字幕、语音转写以及搜索词和商品名，去重后共 45.4 万条，用中文向量模型 BAAI/bge-small-zh-v1.5 编码，再在训练集拟合 32 维 PCA 进表格，并构造严格早于当天的历史兴趣中心计算余弦相似度。行为流按用户串联，前 14 天预热，训练期每 2 条抽 1 条、验证测试每 8 条抽 1 条，历史仍使用抽样前记录，抽取最近 12 条有序序列与 3 天、25 天日级统计。属性与热度扣除本人当次行为并禁用退出时间差。当次播放秒数与互动仅用于生成标签 Y。','outputs/eda/analysis.json，schema.example。处理见 02_build_dataset.py、02b_extract_realtime_session.py、03_encode_text_embeddings.py 与 utils_eval.py。')
box(100,222,390,54,'原始信息类别',22,navy,white,true,'center','rect','Panel heading')
box(536,222,800,54,'分类预处理与防泄露策略',22,blue,white,true,'center','rect','Panel heading')
box(1382,222,438,54,'模型输入 X 与目标 Y',22,teal,white,true,'center','rect','Panel heading')
box(100,290,390,138,'1. 中文非结构化文本\n标题/OCR/ASR · 搜索词 · 商品名',18,pale,navy,true)
arrow(496,344,34,30,'rightArrow')
box(536,290,800,138,'BAAI/bge-small-zh-v1.5 向量化（45.4 万去重文本）\n• 训练集拟合 32 维 PCA 压缩进表格，避免未来泄露\n• 构造严格早于当天的历史语义中心，计算余弦相似度',18,pale,ink,false,'left')
arrow(1342,344,34,30,'rightArrow')
box(100,444,390,138,'2. 多场景行为时间流\n视频与搜索/商城/直播记录',18,pale,navy,true)
arrow(496,498,34,30,'rightArrow')
box(536,444,800,138,'时间轴对齐、预热 14 天与分层抽样（211.95 万→51.98 万）\n• 训 1/2、验测 1/8 抽样，历史仍取抽样前全量记录\n• 抽近 12 条有序序列（12×10）+ 3 天/25 天/跨场景统计',18,pale,ink,false,'left')
arrow(1342,498,34,30,'rightArrow')
box(100,598,390,138,'3. 画像、属性与热度快照\n用户属性 · 片长 · 退出热度',18,pale,navy,true)
arrow(496,652,34,30,'rightArrow')
box(536,598,800,138,'清洗编码与事后泄露防护\n• 热度扣除本人点赞/完播/减少推荐，删 10 项不可校正字段\n• 禁用退出时间差（含播放时长）；标准化仅在训练折拟合',18,pale,ink,false,'left')
arrow(1342,652,34,30,'rightArrow')
box(1382,290,438,56,'模型输入 X（早于本次退出）',20,blue,white,true)
box(1382,350,438,386,'• 247 维表格特征\n  画像 + 视频属性 + 校正热度\n  + 多尺度行为统计\n  + 32 维文本 PCA 与语义匹配\n  + 跨场景与交叉特征\n\n• 12 × 10 有序行为序列\n  最近 12 条已完结记录',18,pale,ink,false,'left')
box(100,752,390,138,'4. 当次曝光反馈\n当次播放秒数 · 6 类互动',18,mint,teal,true)
arrow(496,806,34,30,'rightArrow',teal)
box(536,752,800,138,'真实记录切分示例（+0s 播1s → +3s 播2s → +13s 搜索 → +66s 播52s）\n• 第 4 条的输入 X 仅含前 2 次播放、1 次搜索与候选属性\n• 当前“播放 52 秒”与本次互动严格隔离，仅用于生成标签 Y',18,mint,ink,false,'left')
arrow(1342,806,34,30,'rightArrow',teal)
box(1382,752,438,138,'预测目标 Y（519,820 样本）\n显式互动（0/1）· 深看（≥10s）\n归一化相对观看时长',18,mint,teal,true)
footer('播放至少 10 秒称为深看；互动含点赞、评论、分享、关注、收藏、下载。中文文本均经 BGE 编码后进入后续分析与建模。',21)
slide('最近 10 条的行为与下一条反馈有多大关系？','先把观看至少 10 秒称为深看。每位用户先在自己的各个分组内计算比率，再让用户等权。深看组有 112 名用户，互动组有 94 名用户。同一用户内也能看到连续性，但推荐内容本身可能连续，不能据此认定因果。','outputs/eda/analysis.json，recent.train。2025 年 9 月 15 日至 10 月 26 日，历史充足的 829,573 次曝光。')
for(const [j,key] of ['deep','eng'].entries()){
 const a=eda.recent.train[key],x=100+j*880,lab=j?'互动':'深看'
 heading(x,232,840,'前 10 条的'+lab+'次数与下一条'+lab+'率')
 chart(x,322,840,421,a.labels,[[lab+'率',a.matched.map(pct),j?teal:blue]],{type:'line',max:j?.18:.8,format:'0.0%',ticks:'0%',sz:20})
 box(x,782,840,92,`同一批用户，最高组比最低组高 ${fmt(a.diff.mean*100,2)} 个百分点`,22,pale,navy,true)
}
footer('同一用户的反馈有连续性。保留观看顺序，会比只看平均值更有用吗？')
slide('只看最近几天，会遗漏长期习惯吗？','用过去两段历史的深看率估计当天深看率，每个用户先算日均误差，再对用户平均。两段历史取均值比单用长期低 0.60 个百分点，比单用短期低 0.85 个百分点。这里验证的是日级反馈率，不能直接推断单条视频预测的增益。','outputs/eda/analysis.json，history。9 月 29 日至 10 月 26 日，近 3 天、此前 25 天、当天分别至少有 30、100、10 条记录。')
const hist=eda.history
heading(100,230,734,'同一个人的两段历史');heading(865,230,955,'估计当天深看率的平均绝对误差（百分点）')
box(100,335,735,122,pc(hist.gap10),54,'none',blue,true)
box(100,450,735,112,'的用户日里，近 3 天与此前 25 天的\n深看率相差至少 10 个百分点。',23)
detail(110,643,703,195,'样本怎样计算？','一名用户的一天算一个用户日。这里比较了 117 人的 2,412 个用户日。')
chart(866,332,950,496,['仅近 3 天','仅此前 25 天','两者均值'],[['误差（百分点）',['short','long','avg'].map(k=>+fmt(hist.mae[k]*100,2))]],{max:13,ticks:'0',format:'0.00',highlight:['#91ADD9',sky,blue],sz:22})
footer('长短期深看率取均值后误差更小。这能否改善单条曝光预测，还需要重训验证。')
slide('相似的文本，在不同场景下意味着同一种兴趣吗？','所有视频标题、字幕、语音转写及搜索词、商品标题均先经第 5 页的中文 BGE 向量模型编码。在同一批曝光上，分别计算候选视频与三种历史文本中心的余弦相似度。每名用户独立分成五档，再对各档的深看率等权平均。视频历史两组的关联为正，搜索与商城组为负。即使按视频时长分层，方向也未改变。','outputs/eda/analysis.json，semantic.common 和 semantic.within_duration。训练期 9 月 29 日至 10 月 26 日。')
const sem=eda.semantic.common
heading(100,230,1070,'从文本相似度最低组到最高组，深看率如何变化？');heading(1200,230,620,'最高组减最低组')
const sems=['sh_comb','lg_comb','cross'],sn=['近 3 天视频','此前 25 天视频','搜索与商城']
chart(100,321,1050,495,['最低','第 2 组','第 3 组','第 4 组','最高'],sems.map((k,j)=>[sn[j],sem[k].deep.matched.map(pct)]),{type:'line',min:.40,max:.56,ticks:'0%',format:'0.0%',data:false})
table(1200,338,[335,285],335,[['历史文本','差值（百分点）'],...sems.map((k,j)=>[sn[j],(j<2?'+':'')+fmt(sem[k].deep.diff.mean*100,2)])],20)
lineText(1204,707,615,140,'三种文本均有记录的 105 名用户，共 216,013 条曝光。',22)
footer('跨场景语义相似度与深看呈负关联。我们将它与视频兴趣分开建模，再检验实际贡献。')
slide('为什么要分别预测互动、深看和相对时长？','一条八秒视频只看一遍就看完了，却达不到十秒门槛。另一条一分钟的视频看了十五秒，已经深看却只看了四分之一。因此我们用三个互补目标描述同一次曝光。这里的互动反映动作发生，评论也可能是负面态度。','outputs/eda/analysis.json，targets.joint、targets.duration_valid。标签定义见 src/02_build_dataset.py。')
for(const [j,[t,a,b,c]] of [['显式互动','是否主动反馈？','点赞、评论、分享、关注、收藏或下载，任一发生记 1。','49.1% 的互动记录中，播放不足 10 秒。'],['深度观看','是否愿意停留？','播放至少 10 秒记 1，\n不足 10 秒记 0。','95.5% 的深看记录没有发生显式互动。'],['相对观看时长','播放了片长的多少？','播放秒数除以片长（至少按 1 秒计），比例封顶为 2 再除以 2。缺失片长时跳过。','15,679 条记录已播满片长，\n却不足 10 秒。']].entries()){
 const x=100+j*580;heading(x,230,560,`任务 ${j+1}　${t}`);lineText(x,311,555,67,a,24,navy,true);lineText(x,388,555,154,b,22);box(x,560,560,134,c,21,pale,blue,true)
}
lineText(100,717,1720,74,'示例　60 秒的视频播放了 15 秒，用户没有互动。',23,ink,true)
box(100,799,1720,85,'互动标签 0　　　　　深看标签 1　　　　　相对时长目标 0.125（播放比例 25%）',24,mint,teal,true)
footer('三个任务能否共享信息？这些信息对训练时未见的用户是否仍然有用？')
divider(2,'把刚才的发现转化为输入，再看模型怎样为三个目标选择信息。')
slide('同一位用户，怎样同时描述近期状态与长期偏好？','短期和长期分别看近三个完整自然日、再往前二十五天，早期历史不足时只用已有记录。近期窗口按条数更新，与日级历史可以重叠。最近十二条行为自身的跨度中位数为 6.4 分钟，队列也可以跨日。','src/utils_eval.py 的 get_feature_sets，src/02b_extract_realtime_session.py，robustness_audit.json 的 rolling_sequence_timespan。')
heading(100,222,1720,'从数据发现到模型输入')
table(100,309,[355,511,537,317],385,[['数据线索','构造方法','输入示例','对应专家'],['近期反馈连续','保留顺序并汇总最近行为','12 条序列、近期互动率','E0 近期'],['短期状态变化','聚合近 3 天记录','深看率、近期文本匹配','E1 短期'],['长期行为基准','聚合此前 25 天记录','按片长分组的观看偏好','E2 长期'],['场景语义方向不同','单独处理跨场景行为与画像','搜索、商城与用户属性','E3 场景与画像'],['视频与兴趣匹配','用 BGE 编码文本并加入属性','标题、字幕、语音转写、热度','E4 内容']],20)
lineText(100,709,1720,71,'每条行为记录包含 10 个字段，取最近 12 条组成序列。',24,blue,true)
lineText(100,787,1710,101,'有效标记、互动、点赞、深看、完播、负反馈、播放时长、相对时长、视频长度和跨场景标记。表格另汇总近期趋势、日级历史及交叉项。',21)
footer('树模型读取 247 维表格特征。神经网络按来源组织特征，并额外读取 12 × 10 的历史序列。',22)
slide('五类信息如何服务于三个预测任务？','我们假设三个任务对历史的依赖不同，因此让每个任务自己选择专家权重。树模型擅长利用统计特征，序列网络保留顺序，我们检验两者能否互补。每个专家将一类信息编码为向量。近期专家用 GRU 读取行为顺序，并用候选内容作为查询做目标注意力。三组门控各自给五个专家分配权重，加上共享残差后交给三个任务塔。绿色分支对同样三个目标分别建树。最后一一对应取平均。','src/05_train_mmoe.py 的 ThreeTimescaleGatedMMoE.forward 与 src/04_train_baselines_and_ablation.py 的 fit_tuned_lgb_ensemble。')
box(100,214,1320,58,'五专家 MMoE 共享行为表示，三个任务各自分配权重',25,blue,white,true,'center','rect','Panel heading')
box(1450,214,370,58,'LightGBM 集成',25,teal,white,true)
box(100,284,1320,54,'候选内容编码器为近期专家提供注意力查询，同时向五个专家提供内容向量',20,pale,navy,true)
for(const [j,t] of ['E0 近期行为','E1 短期状态','E2 长期偏好','E3 场景与画像','E4 视频内容'].entries()){
 const x=100+j*266;arrow(x+112,342,28,22);box(x,368,255,84,t+'\n'+['GRU + 目标注意力','近 3 天','此前 25 天','跨场景记录','文本与属性'][j],19,pale,blue,true);arrow(x+112,456,28,22)}
box(100,482,1320,52,'五个专家输出共享向量，由三组门控按任务加权组合',21,blue,white,true)
box(100,544,1320,42,'三门控共用 31 维用户行为状态（同步分发至以下三个门控）',19,mint,teal,true)
for(const [j,t] of ['互动','深看','时长'].entries()){
 const x=100+j*448;arrow(x+198,590,28,22,'downArrow',teal);box(x,616,424,58,t+'门控',22,mint,teal,true);arrow(x+198,678,28,22)}
box(100,704,1320,42,'共享特征旁路（表格特征残差，同步接入以下三个预测塔）',19,'#DCE9FF',navy,true)
for(const [j,t] of ['互动','深看','时长'].entries()){
 const x=100+j*448;arrow(x+198,750,28,22);box(x,776,424,60,t+'预测塔',22,pale,navy,true)}
box(1450,284,370,168,'247 维表格特征',23,mint,teal,true);arrow(1619,466,32,74,'downArrow',teal)
box(1450,554,370,156,'三个任务独立建树\n各用三种配置集成',22,mint,teal,true);arrow(1619,720,32,48,'downArrow',teal)
box(1450,776,370,60,'三项预测值',22,teal,white,true)
for(const x of [298,746,1194,1621])arrow(x,840,28,24)
box(100,868,1720,60,'每项预测分别取平均　　50% 神经网络预测值 + 50% 树模型预测值',23,navy,white,true)
for(const [j,t] of ['互动概率','深看概率','归一化相对时长'].entries()){
 arrow(366+580*j,932,28,22);box(100+580*j,958,560,58,t,22,pale,blue,true)}
divider(3,'我们依次检验输入特征、专家依赖、序列编码和两个分支的互补性。')
slide('怎样判断模型能否预测下一次反馈？','互动与深看都在同一位用户内部排序。至少要有 20 条视频且正负例都存在，互动有 99 名用户、深看有 123 名。时长取 60,284 条有效曝光上的平均绝对误差。用户内 AUC 按用户重抽样 2,000 次，时长按用户整群重抽样 1,000 次。AUC 衡量排序能力，并不等于分类准确率。','src/utils_eval.py 的 evaluate_predictions、paired_within_user_test，outputs/results/traditional/metrics.json 的 splits。')
for(const [j,[a,b,w]] of [['预热','9/1 至 9/14',289],['训练集　414,884 条','9/15 至 10/26',522],['验证集　18,021 条','10/27 至 11/2',410],['测试集　86,915 条','11/3 至 11/30',457]].entries()){
 const x=[100,403,939,1363][j];box(x,235,w,82,a,23,j===3?teal:blue,white,true);box(x,317,w,75,b,22,j===3?mint:pale)
}
heading(100,455,835,'互动与深看　用户内 AUC 越高越好');heading(971,455,849,'相对时长　NMAE 越低越好')
lineText(111,542,810,139,'对同一用户，随机取一条正例和一条负例。模型能把正例排在前面的概率有多高？',23)
lineText(111,697,803,146,'每人先算 AUC，再等权平均。\n随机排序约为 0.5，完美排序为 1。',22,navy,true)
lineText(985,542,816,139,'计算预测值与真实归一化时长的绝对差，再对所有片长有效的曝光取平均。',23)
lineText(985,697,815,146,'同一条视频的目标为 0.125，若预测为 0.200，这条记录的误差为 0.075。',22,navy,true)
footer('按用户重抽样估计差值的 95% 置信区间。区间不含零时记为显著，未校正多重比较。',22)
slide('固定树模型，增加行为特征能提升多少？','三版都用相同的 LightGBM 三配置集成及选轮规则。基础组已有视频属性、校正热度、画像和近三天行为。增加最近十条的六项统计，互动 AUC 高出 0.0833。再加入完整特征，仍高出 0.0434。先加什么会影响各步的增量，这些差异不能当成独立贡献率。','outputs/results/traditional/metrics.json 与 paired.json。Full 使用原有同协议预测，已经复核测试行与标签。')
const stages=['lgb_Basic','lgb_Recent','lgb_Full'].map(k=>base[k])
heading(100,230,1020,'固定 LightGBM 训练流程，逐步增加信息');heading(1150,230,670,'互动 AUC 的两步增益')
table(100,319,[312,234,234,240],335,[['特征组',...labels],...stages.map((m,i)=>[['Basic（66 维）','Recent（72 维）','Full（247 维）'][i],...values(m)])],21,3,true)
lineText(100,669,1022,206,'Basic 已含画像、视频属性、热度和近 3 天统计。Recent 再加最近 10 条的六项统计。Full 继续加入长期习惯、文本、跨场景与交叉特征。',22)
chart(1160,337,650,489,['增加近期统计','补齐其余特征'],[['互动 AUC 增益',[1,2].map(j=>pct(stages[j][metrics[0]]-stages[j-1][metrics[0]]))]],{max:.105,ticks:'0.00',sz:20,highlight:[blue,teal]})
footer('从 Basic 到 Full，互动 AUC 提高 0.1267，深看 AUC 提高 0.0744，时长误差降低 7.90%。',22)
slide('在完整融合系统中，哪些时间尺度最有用？','这一页对两个分支同时做删减并重训。近期指视频滚动历史，其他场景信息单独保留。日级估计中长短期均值有帮助，但在已经有近期信息时，继续预测每条视频的额外收益有限。本轮树模型直接用时间验证集选轮，绝对分数与原主表分开看。',source4+' E3 时间尺度消融。')
const scale=study['E3 时间尺度消融']
heading(100,235,1020,'两个分支同步移除对应的视频历史')
table(100,332,[349,216,218,237],470,[['保留的时间尺度',...labels],...['短期与长期','仅近期','近期与短期','近期与长期','三尺度'].map(k=>[k,...values(scale.models[k],5)])],20,5,true)
heading(1150,235,670,'两组关键对照')
detail(1150,326,670,240,'移除近期行为','互动 AUC 降低 0.1122，深看 AUC 降低 0.06535，时长误差增加 0.0112。三项差异均显著。')
detail(1150,593,670,248,'在近期基础上加入日级历史','三尺度相对仅近期的深看 AUC 增加 0.0009。三项差值区间均包含零。')
footer('本页统一用时间验证集选轮。日级深看率估计与逐条曝光预测是两个不同问题。')
slide('语义关联能否转化为额外的预测能力？','对应第一章的语义分析。这里固定标准 LightGBM，用相同训练期逐组移除特征。相似度与观看有统计关联，不保证加入一整组特征后一定产生同等增量。跨场景信息与近期行为有重叠。','实验报告第三节，标准 LightGBM 的特征消融。')
heading(100,230,1030,'固定标准 LightGBM，逐组删除并重训')
table(100,334,[370,214,214,232],375,[['特征配置',...labels],['完整特征','0.7423','0.7287','0.1389'],['移除中文语义','0.7411','0.7233','0.1422'],['移除跨场景','0.7417','0.7280','0.1394']],20,-1,true)
lineText(103,746,1020,123,'该组实验只用训练集拟合，基准为单配置树模型。第 15 页使用重训集成。',21)
heading(1160,230,660,'从关联到增量')
detail(1160,330,660,226,'视频文本','去掉中文语义后，深看 AUC 显著下降约 0.005。互动变化不显著。')
detail(1160,597,660,245,'跨场景记录','跨场景文本相似度和深看率负相关，但去掉这组信息后，两个排序指标的变化都很小。')
footer('保留来源差异有助于检验假设。当前数据中，跨场景特征对排序的额外贡献有限。')
slide('不同任务是否依赖相同的行为信息？','对训练好的 MMoE 逐个屏蔽专家，将剩余权重重新归一化，保留共享旁路。正数代表性能损失，负数代表有所改善。近期专家的损失最大，因此下一步只替换网络结构，检查能否从有序输入获得额外信息。','outputs/results/mmoe_gate_analysis.json，expert_masking.mask_one_expert。')
const exp=['realtime','short_3d','long_25d','cross_prof','content'].map(k=>gates[k]);const expNames=['近期','短期','长期','场景','内容']
heading(100,227,1720,'逐一屏蔽专家，其余权重重新归一化。正数表示性能变差')
for(const [i,k] of metrics.entries()){
 const x=100+580*i,metric=['互动 AUC 降幅','深看 AUC 降幅','时长 NMAE 增幅'][i]
 box(x,310,560,67,metric,22,'none',navy,true)
 chart(x,388,560,392,expNames,[[metric,exp.map(a=>pct((i===2?1:-1)*a['delta_'+k]))]],{min:[-.01,0,-.001][i],max:[.03,.036,.005][i],ticks:i===2?'0.000':'0.00',axis:15,sz:15,highlight:[blue,'#96B9EC','#96B9EC','#96B9EC','#96B9EC']})
}
lineText(100,796,1720,90,'场景与画像专家的深看权重平均为 28.7%，屏蔽后 AUC 仅下降 0.0020。门控权重无法直接解释贡献大小。',20)
footer('三个任务对近期专家都最敏感。只用近期统计是否足够，还是应该保留观看顺序？')
slide('序列编码模块能否进一步改善预测？','A 到 B 同时改变了序列输入、网络容量和编码结构，因此无法把收益全部归给某一层。B 到 C 的深看差异未达显著。C 到 D 的深看 AUC 下降约 0.0030，互动增益未达显著。保留五专家网络是为了检验按任务组合信息的假设。','robustness_audit.json，unified_blend_train_only_metrics 与 significance.ladder_train_only。')
const ar=['single_mlp_tronly','single_mlp_gru_attn_tronly','fixed_blend_tronly','soft_gated_mmoe_tronly'].map(k=>audit.unified_blend_train_only_metrics[k])
for(const [j,[t,a]] of [['A　单塔 MLP','使用表格输入'],['B　单塔序列','加入 GRU 和注意力'],['C　静态加权五专家','按信息来源分组'],['D　动态门控五专家','各任务学习门控权重']].entries()){
 const x=100+j*448;box(x,237,376,76,t,22,j===1?teal:blue,white,true);box(x,313,376,85,a,20,pale);if(j<3)arrow(x+385,298,54,32,'rightArrow')}
table(100,458,[168,243,240,249],395,[['网络',...labels],...ar.map((m,j)=>['ABCD'[j],...values(m)])],21,2,true)
detail(1062,471,752,170,'序列编码有多大帮助？','B 减 A 的深看 AUC 差为 +0.0078，95% 区间为 [+0.0045, +0.0116]。')
detail(1062,673,752,173,'五专家与门控是否必要？','C 相对 B 的深看差异未达显著。D 相对 C 下降 0.0030，未显示稳定优势。')
footer('四种网络均使用相同的三个随机种子，在训练集拟合，用验证集早停。')
slide('保留观看顺序，深看预测会更好吗？','每个样本只打乱有效历史位置，十个字段整体移动，保留填充和表格趋势。训练、验证和测试各自打乱，同一种子保持固定。B 与 D 都在相同实现下重跑有序对照，原架构阶梯的数字仅用于上一页。',source4+' E2。')
const seqNames=['B','D'],order=seqNames.map(k=>study['E2 '+k+' 的顺序检验'])
heading(100,231,1720,'同一网络、同一批历史行为，只改变原始序列顺序')
table(100,335,[507,383,395,435],364,[['独立网络训练条件',...labels],...order.flatMap((o,j)=>['打乱重训','按序训练'].map(k=>[seqNames[j]+'　'+k,...values(o.models[k],5)]))],23,-1,true)
for(const [j,o] of order.entries()){
 const t=o.tests['按序训练 − 打乱重训'].deep_within_user_auc
 box(100+880*j,750,840,119,seqNames[j]+' 深看 AUC 增益  +'+fmt(t.diff,5)+'\n95% 区间  ['+fmt(t.ci_low,5)+', '+fmt(t.ci_high,5)+']',22,pale,navy,true)}
footer('两种网络的深看排序都受益于原始顺序。表格中的近期趋势保持不变。')
slide('三个任务共享网络，能节省多少参数？','分别训练三个独立模型，每个只优化自己的任务，再与共享网络比较。单任务模型按任务指标早停，联合模型按综合指标早停。单任务未使用的预测头和门控被冻结，参数量只统计有效训练部分。没有检出显著差异并不证明严格等效。',source4+' E1。')
const share=seqNames.map(k=>study['E1 '+k+' 的多任务学习'].models)
heading(100,233,991,'三个独立网络与一个共享网络');heading(1120,233,700,'有效训练参数（万）')
table(100,332,[317,218,216,240],434,[['模型',...labels],...share.flatMap((o,j)=>['独立三网络','共享网络'].map(k=>[seqNames[j]+' '+k,...values(o[k],5)]))],20,-1,true)
chart(1120,334,700,446,['B 单塔','D 五专家'],['独立三网络','共享网络'].map((k,j)=>[k,share.map(o=>+fmt(o[k].params/1e4,1)),j?blue:'#9CAECD']),{max:170,format:'0.0',ticks:'0'})
lineText(100,809,1700,77,'两种架构中，三个任务的精度差异均未达到显著。参数量不含树模型和文本编码器。',21)
footer('共享主干后，单塔网络的有效训练参数减少 63.1%，五专家网络减少 65.2%。')
slide('融合能否超过两个分支？去掉热度后呢？','先看完整特征。主模型相对树模型的互动差为 −0.0036，区间跨零。相对网络的时长增益也未达显著。只有深看同时超过两边。退出时的热度可能含本人或其他用户的新行为，因此再从所有分支移除热度。两项深看增益仍显著，但不能排除其他时间边界风险。','robustness_audit.json 的 significance.main，no_popularity_sensitivity.json 的 significance。')
const fullRows=[r.gbdt_full,r.mmoe_refit,r.hybrid], noRows=['gbdt_nopop_refit','mmoe_nopop_refit','hybrid_nopop_50_50'].map(k=>no[k].test)
for(let j=0;j<2;j++){
 const x=100+879*j,m=j?noRows:fullRows
 heading(x,236,841,j?'剔除热度及交叉项后重训（232 维）':'保留校正后热度的正式重训（247 维）')
 table(x,334,[242,193,191,215],332,[['分支',...labels],...m.map((v,k)=>[['LightGBM','MMoE','等权融合'][k],...values(v)])],20,3,true)
 box(x,707,841,134,`融合的深看 AUC 比树模型高 ${fmt(m[2][metrics[1]]-m[0][metrics[1]])}，\n比神经网络高 ${fmt(m[2][metrics[1]]-m[1][metrics[1]])}。`,22,j?mint:pale,j?teal:navy,true)
}
footer('考虑到热度快照可能含有事后信息，我们删除 15 项相关特征。两种条件下，深看增益均显著。',22)
divider(4,'上一章在同一模型内逐步替换组件。接下来比较整套预测方案，最后回到模型复杂度的取舍。')
slide('与近期行为基线相比，本文模型的三项指标均有改善','Recent 是保留最近十条信息的 LightGBM。本文还用了更丰富的表格特征和序列网络。三个差值的 95% 区间都不含零，互动为 [0.0173, 0.0641]，深看为 [0.0245, 0.0338]，时长误差的差值为 [−0.0087, −0.0039]。整套方案的优势包含特征工程，融合的单独作用见上一章。','traditional/metrics.json、traditional/hybrid_vs_recent.json 和 robustness_audit.json 的 refit_comparison_metrics。正式重训，11 月 3 至 30 日相同测试集。')
const systems=[base.linear_Basic,base.forest_Basic,base.lgb_Recent,r.hybrid]
for(let j=0;j<3;j++){
 const x=100+580*j,k=metrics[j],v=systems.map(m=>pct(m[k]))
 heading(x,229,559,['互动用户内 AUC ↑','深看用户内 AUC ↑','相对时长 NMAE ↓'][j]);
 chart(x,320,558,394,[(j===2?'Ridge':'LR'),'随机森林','Recent','本文'],[[labels[j],v]],{max:j===2?.21:.92,axis:15,sz:16,ticks:j===2?'0.00':'0.0',highlight:['#BCC9DA','#96AAC5','#488DE1',blue]})
 box(x,740,559,92,(j<2?'+'+fmt(compare[k].diff):'降低 '+fmt(100*compare.relative_error_reduction,2)+'%'),31,pale,blue,true)
 box(x,832,559,51,j===2?'相对 Recent 的误差降幅':'相对 Recent 的 AUC 增量',18,pale,ink)
}
footer('线性与森林用 66 维，Recent 用 72 维，本文用 247 维及序列。完整树分支见第 22 页。',20)
slide('专用监督模型与通用大模型零样本预测对照','OmniBehavior 提供多场景行为历史。我们也想知道，直接给大模型这些信息，能否省去专门训练？从 20 名用户各抽取 30 条曝光。这里仅用这 600 条的结果，不能和上一页全测试集横向比较。10 人可算互动用户内 AUC。提示词漏列了下载并保留旧热度，原始预测没有重新生成。若把两条纯下载正例改为负例，三方互动排序的领先关系保持不变。','llm_benchmark_combined.json 的 unified_models 与 valid_only，robustness_audit.json 的 llm_slice_5act_sensitivity。')
const ll=[llm.local_full.metrics,llm.cloud_deepseek_full.metrics,llm.hybrid_50_50.metrics]
heading(100,228,896,'600 条分层样本，20 名用户');heading(1030,228,790,'相对时长 NMAE（越低越好）')
table(100,330,[349,274,273],327,[['全量上下文','互动 AUC','深看 AUC'],...ll.map((v,j)=>[['Qwen2.5-7B','DeepSeek-Flash','本文模型'][j],...values(v,3).slice(0,2)])],21,3,true)
lineText(102,686,887,175,'大模型根据文字上下文零样本预测。两项 AUC 均在同一用户内计算，互动有 10 名有效用户，深看有 20 名。',21)
chart(1040,323,780,520,['Qwen','DeepSeek','本文'],[['NMAE',ll.map(z=>+fmt(z.rel_nmae,3))]],{max:.30,format:'0.000',highlight:['#A6B7D1','#488DE1',blue],sz:20})
footer('仅保留 DeepSeek 输出合法的 465 条，本文模型的时长误差为 0.147，DeepSeek 为 0.214。',21)
const ladder=await results('validation_v4/ladder/curve')
const auc=ladder.map(a=>a.mean)
if(ladder.length!==8 || Math.abs(auc[7]-study['E4 五折未见用户'].models['主模型'].eng_within_user_auc)>1e-7)throw Error('Incomplete ladder')
slide('面对训练时未见的用户，近期行为仍带来最大单步提升','把用户分成五组，轮流留出一组。每一档都用 LightGBM 与五专家 MMoE 等权融合。加入近期行为后，互动用户内 AUC 从 0.6196 提高到 0.7444，配对差值的 95% 区间为 [0.0842, 0.1634]。再加入日级历史后，全量达到 0.7559。各日档的信息配置不同，不能把差异全部归因于天数。测试用户已有行为历史。','outputs/results/validation_v4/ladder/curve.json，五折合并预测，99 名有效用户。')
heading(100,227,1720,'五折按用户留出，逐步扩大完整融合模型可用的信息范围')
chart(120,309,1660,413,ladder.map(a=>a.label),[['互动用户内 AUC',auc.map(pct)]],{type:'line',min:.50,max:.81,ticks:'0.0000',format:'0.0000',sz:18,axis:16})
for(const [j,[a,b]] of [['视频与热度',fmt(auc[0])+' 增至 '+fmt(auc[1])],['画像基础上加近期行为',fmt(auc[2])+' 增至 '+fmt(auc[3])],['完整历史','互动 AUC 达到 '+fmt(auc[7])]].entries()){
 const x=100+j*580,fill=j===1?mint:pale
 box(x,743,560,65,a,21,fill,ink)
 box(x,808,560,74,b,23,fill,j===1?teal:blue,true)}
footer('同一融合架构按八档信息分别训练。留出用户已有行为记录，零历史新用户仍需单独验证。',21)
slide('近期行为贡献最大，融合的额外收益集中在深看','如果业务只优化互动排序，完整的树模型很有竞争力。多任务网络的主要收益是参数共享，动态门控没有展示稳定的额外精度优势。用户只有 200 人，热度快照和退出时间仍有局限。未见用户实验不等于新账号冷启动。',source4+' E1 至 E4，传统基线报告与主报告。')
for(const [j,[v,t,desc]] of [['+0.0833','首先利用近期行为','加入最近 10 条的六项统计，互动 AUC 从 0.6391 提高到 0.7224。'],['+0.0434','再加入多源特征','进一步加入丰富的行为统计、文本和交叉特征，互动 AUC 达到 0.7658。'],['+0.0039','融合改善深看排序','主实验的深看 AUC 从树模型的 0.7357 提高到 0.7396，也超过独立神经网络。']].entries()){
 const y=247+211*j;box(100,y,387,174,v,40,pale,blue,true);detail(538,y,1260,161,t,desc)}
footer('五专家网络共享三个任务的主干，有效训练参数比三个独立网络合计少 65.2%。')
slide('数据来源与研究分工','数据来自 OmniBehavior 中文数据集。我们在项目中复核日志、构造特征、训练与比较模型，并核查各项结果。欢迎老师提问。','OmniBehavior 原论文 arXiv:2604.08362 及中文数据集。')
heading(100,236,1720,'原始资料')
lineText(107,332,1686,84,'数据集　Hugging Face  /  jiawei-ucas/OmniBehavior（中文日志）',25)
lineText(107,423,1686,84,'论文与代码　arXiv:2604.08362　　　　GitHub  /  icip-cas/OmniBehavior',25)
heading(100,548,1720,'研究工作分工')
table(100,643,[540,580,600],181,[['数据分析','预测建模','实验与汇报'],['日志审计与行为规律分析','特征构建与双分支训练','对照检验、可视化与答辩']],22)
footer('感谢各位老师，欢迎提问。')
if(meta.length!==28) throw Error('Unexpected slide count')
await fs.writeFile(dir+'meta.json',JSON.stringify(meta,null,2))
await(await PresentationFile.exportPptx(p)).save(dir+'content.pptx')
console.log(meta.map((v,i)=>[i+1,v.title,v.charts.length,v.tables]))
