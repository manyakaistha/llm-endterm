// node scripts/check_lesson.mjs TOPIC
import fs from 'node:fs'; import katex from 'katex';
const id=process.argv[2], s=fs.readFileSync(`content/learn/${id}.md`,'utf8'), e=[]; const B=JSON.parse(fs.readFileSync('data/bank.json','utf8')), Q=Object.fromEntries(B.questions.map(q=>[q.id,q]));
if((s.replace(/\\\$/g,'').match(/\$/g)||[]).length%2)e.push('unbalanced $');
for(const m of s.replace(/\\\$/g,'').matchAll(/\$\$([\s\S]+?)\$\$|\$([^$]+?)\$/g)){try{katex.renderToString(m[1]??m[2],{throwOnError:true,strict:false})}catch(x){e.push('KaTeX: '+x.message.slice(0,150))}}
const p=[...s.matchAll(/\{\{pyq:(\w+)\}\}/g)].map(m=>m[1]); if(new Set(p).size!==p.length)e.push('repeated pyq'); const fam=new Map(), most=new Set(B.questions.filter(q=>q.top===id).map(q=>q.fam)).size<6?2:1; /* topics with few families may show two of one */
for(const i of p){const q=Q[i];if(!q){e.push('unknown question '+i);continue}if(q.p===B.held)e.push('held-out paper, do not embed '+i);if(q.flag)e.push('disputed key, do not embed '+i);fam.set(q.fam,(fam.get(q.fam)||0)+1);if(fam.get(q.fam)>most)e.push(`too many from one family: ${q.fam}`)}
const least={foundations:0,data:3}[id]??5; /* the data topic has few recent questions */ if(p.length<least||p.length>9)e.push(p.length+' pyq embeds, want '+least+' to 9');
for(const m of s.matchAll(/^(.*)\{\{(\w+):(\w+)\}\}(.*)$/gm)){if(m[1].trim()||m[4].trim())e.push('embed must be alone on its line: '+m[0].slice(0,80));if(m[2]==='widget'&&!['rope','relpos','kvcache','mask','decoding','attention','transformer','norm','pairs'].includes(m[3]))e.push('unknown widget '+m[3])}
/* a bare <s> or </w> would be read as HTML */ {const t=s.replace(/<figure>[\s\S]*?<\/figure>|`[^`\n]*`|\$\$[\s\S]+?\$\$|\$[^$]+\$/g,'');for(const m of t.matchAll(/<\/?[a-zA-Z][^>\n]*>/g))e.push('put this token in backticks: '+m[0].slice(0,40))}
const o=(s.match(/^:::(key|trap|pre|note)/gm)||[]).length,c=(s.match(/^:::\s*$/gm)||[]).length;if(o!==c)e.push(`boxes: ${o} opened, ${c} closed`);
for(const b of s.matchAll(/^:::(?:key|trap|pre|note).*\n([\s\S]*?)^:::\s*$/gm))if(b[1].includes('{{'))e.push('embed inside a box');
if(/^# /m.test(s))e.push('no H1, the page adds it'); if(/\u2014/.test(s))e.push('em dash found'); for(const w of ["let's",' simply ','In this lesson'])if(s.toLowerCase().includes(w.toLowerCase()))e.push('avoid: '+w.trim());
if(!/^## Key terms\s*$/m.test(s))e.push('Key terms missing');else{const n=(s.split(/^## Key terms\s*$/m)[1].match(/^- \*\*.+?\*\*:? .+$/gm)||[]).length;if(n<6)e.push('only '+n+' key terms parsed')}
for(const m of s.matchAll(/<figcaption>(.*?)<\/figcaption>/gs))if(/`|\*\*/.test(m[1]))e.push('Markdown does not work inside a caption: '+m[1].slice(0,50));
const words=s.replace(/<figure>[\s\S]*?<\/figure>|\$\$[\s\S]+?\$\$|\$[^$]+\$|\{\{.*?\}\}/g,' ').split(/\s+/).length; if(words<1100||words>3300)e.push(words+' words, want 1400 to 2600');
console.log(e.length?e.join('\n'):`VALID ${id}: ${words} words, ${p.length} pyq`);process.exit(e.length?1:0);
