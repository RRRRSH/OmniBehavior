"""Offline review page and standalone vector figures from the numeric audit."""
import json
from math import log10
from html import escape
from pathlib import Path

OUT=Path(__file__).resolve().parents[1]/"outputs/eda"
blue,teal,orange,ink,gray="#294bd7","#007e76","#c45022","#142b46","#49647e"
pal=[blue,teal,orange]
white="#ffffff"
def txt(x,y,t,size=18,c=ink,a="start",b=500):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{b}" text-anchor="{a}">{escape(str(t))}</text>'

def line(x,y,u,v,c="#d8e1ef",w=1):
    return f'<path d="M{x} {y} L{u} {v}" fill="none" stroke="{c}" stroke-width="{w}"/>'

def rect(x,y,w,h,c):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="{c}"/>'

def pair(x,title,labels,data,limits,legends,digits=1):
    s=txt(x,43,title,25,ink,b=700)
    for j,key in enumerate(legends):
        s+=line(x+j*174,84,x+j*174+27,84,pal[j],5)+txt(x+j*174+35,90,key,16)
    lo,hi=limits
    def y(v):return 380-243*(v-lo)/(hi-lo)
    for v in [lo,(hi+lo)/2,hi]:
        s+=line(x+58,y(v),x+494,y(v))+txt(x+47,y(v)+6,f"{v:g}%",16,gray,"end")
    xs=[x+84+386*i/(len(labels)-1) for i in range(len(labels))]
    for xx,lab in zip(xs,labels):s+=txt(xx,413,lab,17,gray,"middle")
    for j,series in enumerate(data):
        ys=[y(v*100) for v in series]
        for xx,yy,xx2,yy2 in zip(xs,ys,xs[1:],ys[1:]):s+=line(xx,yy,xx2,yy2,pal[j],4)
        for i,(xx,yy,v) in enumerate(zip(xs,ys,series)):
            lab=f"{v*100:.{digits}f}%"
            s+=f'<circle cx="{xx}" cy="{yy}" r="6" stroke="white" stroke-width="2" fill="{pal[j]}"><title>{lab}</title></circle>'
            if len(data)==1 or i in [0,len(xs)-1] and j==2:
                s+=txt(xx,yy-14 if j!=2 or i==0 else yy+25,lab,17,pal[j],"middle",700)
    return s

def grid(headers,rows):
    return '<table><thead><tr>'+''.join(f'<th>{t}</th>' for t in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{t}</td>' for t in row)+'</tr>' for row in rows)+'</tbody></table>'

def ci(d):
    return f"{d['mean']*100:+.2f} [{d['lo']*100:+.2f}, {d['hi']*100:+.2f}]"

def render():
    a=json.loads((OUT/'analysis.json').read_text('utf8'))
    sections=[]
    def section(name,title,intro,svg,body,method):
        fig=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 460" width="1160" height="460" font-family="Microsoft YaHei, sans-serif" role="img" aria-label="{title}"><rect width="1160" height="460" fill="white"/>{svg}</svg>'
        (OUT/f'{name}.svg').write_text(fig,'utf8')
        sections.append(f'<section id="s{name[0]}"><small>0{name[0]}　/　{name[2:]}</small><h2>{title}</h2><p>{intro}</p>{fig}{body}<aside>{method}</aside></section>')
    s=a['schema']
    scene=sorted(s['events'],key=s['events'].get,reverse=True)
    svg=txt(40,45,"91 天内各场景事件量",24,b=700)+txt(650,45,"单个用户的连续事件",24,b=700)
    for q in range(3,7):
        x=175+68*(q-3)
        svg+=line(x,64,x,411)+txt(x,438,['1千','1万','10万','100万'][q-3],15,gray,'middle')
    svg+=txt(560,438,'条（对数轴）',16,gray,'end')
    for i,(k,(sec,kind,detail)) in enumerate(zip(scene,s['example'])):
        y=100+i*61;count=s['events'][k]
        x=175+68*(log10(count)-3)
        svg+=txt(40,y,k)+line(175,y-6,x,y-6,teal,3)+f'<circle cx="{x}" cy="{y-6}" r="7" fill="{blue}"/>'+txt(575,y,f'{count:,}',20,ink,'end',700)
        if i<5:svg+=line(691,y,691,y+61,"#aec4df",3)
        svg+=f'<circle cx="691" cy="{y-6}" r="7" fill="{teal if kind=="搜索行为" else blue}"/>'
        svg+=txt(719,y,f'+{sec} 秒',18,gray)+txt(825,y,kind,19,b=700)+txt(957,y,detail,18)
    schema=[
        ('视频浏览','caption、ocr、asr、duration','watch.play_duration、like、share 等'),
        ('直播间','live_title、live_category','watch.play_duration、click_cart'),
        ('商城购物','item_title、item_price','cart.is_add_to_cart、purchase.is_pay'),
        ('搜索行为','关键词记录在动作中','search.keyword、click.click_cnt'),
        ('广告推荐','industry_main、show_cnt','conversion.conversion_cnt'),
        ('电商客服对话','ticket_category、product_name','dialogue.content、purchase.paid')]
    section("1_structure","91 天内记录了 211.95 万条事件，短视频占 91.8%",
        "原始文件按用户组织。用户画像之外，行为历史中的每条事件包含时间、场景、上下文和动作。右图是同一用户连续六条真实记录，只保留相对秒数和行为类型。",
        svg,grid(['场景','有记录的用户','上下文字段示例','动作字段示例'],[(k,s['users'][k],ctx,act) for k,ctx,act in schema]),
        "2025 年 9 月 1 日至 11 月 30 日，200 人中 187 人有视频浏览。窗口外 1,017 条未计入。时间轴取按文件名排序首个符合条件的例子（六条、首尾为视频、第三条搜索、时间互异、跨度不超过 15 分钟）。广告只有日期，不参与秒级排序。视频时间接近退出时刻。字段存在不代表发生加购或支付，仍需读取布尔值。")
    r=a['recent']['train'];d,e=r['deep'],r['eng']
    svg=pair(36,'下一条视频的深看率',d['labels'],[d['matched']],(0,80),['前 10 条中的深看次数'])+pair(622,'下一条视频的互动率',e['labels'],[e['matched']],(0,16),['前 10 条中的互动次数'])
    body=grid(['上一窗口与当前反馈','有效用户','匹配曝光','最高组减最低组，百分点 [95% 区间]'],[(name,z['diff']['n_users'],f"{z['matched_n']:,}",ci(z['diff'])) for name,z in [('深看',d),('互动',e)]])
    g=a['recent']['gap_1_1800s']
    section("2_recent","同一用户连续深看后，下一条视频也更可能被深看",
        "前 10 条只有 0 至 1 条深看时，下一条深看率为 23.4%。前 10 条有 8 至 10 条深看时，升至 65.7%。互动也呈类似趋势。",
        svg,body,f"9 月 15 日至 10 月 26 日，按退出时刻排序，历史不足 10 条则跳过，共 {d['n']:,} 次曝光。每人每档至少 10 条，先求个人组内率，再对相同用户等权平均。只保留与上次视频记录间隔 1 秒至 30 分钟的样本时，深看差仍为 {g['deep']['diff']['mean']*100:.1f} 个百分点。连续性可能同时来自推荐和用户状态，不能归因于单一机制。")
    h=a['history']
    svg=txt(38,50,'近 3 天与此前 25 天的深看率差',23,b=700)+txt(625,50,'估计当日深看率的平均绝对误差',23,b=700)
    for j,(lab,b) in enumerate(zip(['≤ −10','−10 至 −5','−5 至 +5','+5 至 +10','> +10'],h['bins'])):
        y=112+j*61
        svg+=txt(40,y,lab)+rect(173,y-19,b[1]/4,24,blue if j==2 else teal)+txt(545,y,f"{b[1]:,}",19,ink,'end')
    svg+=txt(40,432,'差值单位为百分点，条形长度表示用户日数',17,gray)
    for j,(lab,key) in enumerate([('仅近 3 天','short'),('仅此前 25 天','long'),('两者均值','avg')]):
        y=136+j*100;z=h['mae'][key]*100
        svg+=txt(626,y,lab)+rect(762,y-22,z*25,28,teal if j==2 else blue)+txt(1120,y,f"{z:.2f}",20,ink,'end',700)
    svg+=txt(625,432,'误差单位为百分点，越低越好',17,gray)
    section("3_history","近期和长期深看率各有信息，简单平均的误差更低",
        f"在 {h['users']} 人的 {h['days']:,} 个用户日中，两个窗口深看率的绝对差中位数为 {100*h['median_gap']:.2f} 个百分点。{100*h['gap10']:.1f}% 的用户日差距达到 10 个百分点。一个用户日指一名用户的一天。",
        svg,grid(['误差差值，负数表示均值更好','百分点 [95% 区间]'],[('均值减长期',ci(h['avg_minus_long'])),('均值减短期',ci(h['avg_minus_short']))])+
        f"<p>按原窗口大小随机重分每人过去 28 天的深看标签，差距达到 10 个百分点的比例约为 {100*h['random_split_gap10']:.1f}%。这只模拟独立随机分配，不保留行为连续性。长短期差异也可能来自内容供给或使用情境。</p>",
        "9 月 29 日至 10 月 26 日。近 3 天、此前 25 天和当日至少分别有 30、100、10 条视频。以两个历史率或其等权均值估计当天深看率，绝对误差先按人平均，再跨人等权。左图分组左开右闭。误差衡量用户日反馈率，不是单条视频排序。")
    src=['sh_comb','lg_comb','cross'];labs=['近 3 天视频','此前 25 天视频','搜索与商城']
    m=a['semantic']['common']
    svg=pair(36,'深看率',['最低','第 2 组','第 3 组','第 4 组','最高'],[m[k]['deep']['matched'] for k in src],(40,56),labs)+pair(623,'互动率',['最低','第 2 组','第 3 组','第 4 组','最高'],[m[k]['eng']['matched'] for k in src],(2,7),labs)
    svg+=txt(580,450,'各用户的文本相似度五分组（从低到高）',16,gray,'middle')
    section("4_semantic","越像历史视频，深看率越高。跨场景文本呈相反趋势",
        "三种语义来源使用同一批 105 人、216,013 条曝光。在每个人内部，分别按候选视频与各类历史文本的余弦相似度从低到高分五组，再跨用户等权平均。",
        svg,grid(['最高组减最低组（百分点）','深看差 [95% 区间]','互动差 [95% 区间]','按片长分层后的深看差'],[(l,ci(m[k]['deep']['diff']),ci(m[k]['eng']['diff']),ci(a['semantic']['within_duration'][k])) for k,l in zip(src,labs)]),
        "9 月 29 日至 10 月 26 日的建模抽样。要求三类文本均可用，每人至少 100 条，每档至少 10 条。BGE 视频历史向量对互动加双倍权重，未互动深看每天最多 12 条。跨场景取过去 28 天搜索与商城文本。片长分层在用户和片长档内重新分组，先等权平均各有效档，再等权平均用户。仅反映当前匹配方法下的关联。")
    t=a['targets'];j=t['joint']
    svg=txt(40,48,'互动与深看的联合分布（条）',24,b=700)
    for ix,l in enumerate(['未满 10 秒','至少 10 秒']):
        svg+=txt(251+195*ix,111,l,18,gray,'middle')
    for ix,l in enumerate(['无互动','有互动']):
        svg+=txt(42,196+118*ix,l)
        for iy,z in enumerate(j[ix]):
            svg+=rect(155+iy*195,133+118*ix,190,112,[['#304db0','#426ccc'],['#ddedff','#c1e6e3']][ix][iy])+txt(250+iy*195,198+118*ix,f'{z:,}',25,white if ix==0 else ink,'middle',700)
    b=t['buckets']
    svg+=txt(39,424,'显式互动包括点赞、评论、分享、关注、收藏和下载',17,gray)
    svg+=pair(616,'不同片长下的反馈率',['<10 秒','10–<30','30–<90','≥90 秒'],[[z[k] for z in b.values()] for k in ['deep','finish']],(0,60),['深看率','观看达到片长的比例'])
    section("5_targets","深看、互动和看了多少，描述的是三件事",
        "全部 1,945,331 条视频中，95.5% 的深看没有互动，49.1% 的互动没有看满 10 秒。片长越长，达到 10 秒的比例更高，但播放达到片长的比例更低。",
        svg,grid(['有效片长','曝光数','深看率','播放达到片长','归一化时长均值'],[(k+' 秒',f"{v['n']:,}",f"{v['deep']:.1%}",f"{v['finish']:.1%}",f"{v['mean_ratio']:.3f}") for k,v in b.items()])+
        f"<p>在有片长的记录中，{t['finish_not_deep']:,} 条虽已播放达到片长却不足 10 秒，另有 {t['deep_low_ratio']:,} 条看满 10 秒却不足片长的四分之一。</p>",
        "左图使用所有 91 天视频。右图仅使用片长为正的 1,378,432 条。相对时长目标 = min(播放秒数 / max(片长秒数, 1), 2) / 2。播放可超过片长，达到片长不保证逐帧看完。")
    html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>OmniBehavior · 建模前的五项数据分析</title>
<style>body{margin:auto;background:#eff3f9;color:#142b46;font:17px/1.7 "Microsoft YaHei",sans-serif;max-width:1160px}header,section{background:white;padding:3% 4%;margin:24px 0}header{background:#142b46;color:white}nav{display:flex;gap:20px;flex-wrap:wrap}a{color:#9cdbff}svg{width:100%;height:auto}h1,h2{line-height:1.4}h2{font-size:clamp(22px,3vw,30px);margin:10px 0}small{color:#294bd7;font-weight:bold}aside{border-left:4px solid #4a74d7;padding:10px 15px;color:#41566e;font-size:15px}section{overflow:auto}table{border-collapse:collapse;font-size:15px;width:100%;margin:15px 0 24px}td,th{padding:9px 12px;border-bottom:1px solid #d9e4f4;text-align:right}th{background:#edf3fc}td:first-child,th:first-child{text-align:left}section:first-of-type td{text-align:left}@media print{section{break-before:page}body{font-size:14px}svg{max-height:350px}td,th{font-size:13px}}</style>
<header>OmniBehavior　 /　探索性分析<h1>哪些行为信号值得放进预测模型？</h1><p>2025 年 9 月至 11 月。数据概览与任务定义使用 91 天全量日志。关联分析仅使用训练期，未用 11 月测试结果选择窗口。区间按用户重抽样 3,000 次，取 2.5% 和 97.5% 分位数，未做多重比较校正。</p><nav>""" + ''.join(f'<a href="#s{i}">{i}　{t}</a>' for i,t in enumerate(['数据结构','近期行为','长短期','内容语义','三个任务'],1))+'</nav></header>'+''.join(sections)+'</html>'
    (OUT/'index.html').write_text(html,encoding="utf8")


if __name__=="__main__":
    render()

