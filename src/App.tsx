import {useEffect,useRef,useState,type ReactElement} from 'react';
import {ArrowUp, BookOpen, CalendarDays, FileUp, GraduationCap, Menu, Plus, ShieldCheck, Sparkles} from 'lucide-react';

type Source={id?:string;title:string;url:string;page?:number;category?:string;type?:string};
type Message={role:'user'|'assistant';text:string;sources?:Source[];fallback?:boolean;generation?:string};
type CrawlStatus={status:string;cached_sources?:number};
const ideas=[['Admission process','Eligibility criteria, entrance exams & required documents',GraduationCap],['Find my syllabus','Course structure, modules, exams & resources',BookOpen],['Exam timetable','Dates, schedules, notices & exam guidelines',CalendarDays],['Fee structure','Annual tuition fees, category-wise details',ShieldCheck]] as const;

function renderInline(text:string){
  const tokens=text.split(/(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\[[^\]]+\]\(https?:\/\/[^\s)]+\))/g).filter(Boolean);
  return tokens.map((token,index)=>{
    if(token.startsWith('**')&&token.endsWith('**'))return <strong key={index}>{token.slice(2,-2)}</strong>;
    if(token.startsWith('*')&&token.endsWith('*'))return <em key={index}>{token.slice(1,-1)}</em>;
    if(token.startsWith('`')&&token.endsWith('`'))return <code key={index}>{token.slice(1,-1)}</code>;
    const link=token.match(/^\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)$/);
    if(link)return <a key={index} href={link[2]} target="_blank" rel="noreferrer">{link[1]}</a>;
    return token;
  });
}

function renderAnswer(text:string){
  const blocks:ReactElement[]=[];let listItems:ReactElement[]=[];let listType:'ul'|'ol'|null=null;
  const flushList=()=>{if(!listType||!listItems.length)return;const List=listType;blocks.push(<List className="answer-list" key={`list-${blocks.length}`}>{listItems}</List>);listItems=[];listType=null};
  text.split(/\r?\n/).forEach((line,index)=>{
    const value=line.trim();
    if(!value){flushList();return;}
    const bullet=value.match(/^[-*•]\s+(.+)/);const numbered=value.match(/^\d+[.)]\s+(.+)/);
    if(bullet||numbered){const nextType=bullet?'ul':'ol';if(listType&&listType!==nextType)flushList();listType=nextType;listItems.push(<li key={`item-${index}`}>{renderInline((bullet||numbered)![1])}</li>);return;}
    flushList();
    const heading=value.match(/^(#{1,3})\s+(.+)/);
    if(heading){blocks.push(<h3 className="answer-heading" key={index}>{renderInline(heading[2])}</h3>);return;}
    blocks.push(<p key={index}>{renderInline(value)}</p>);
  });
  flushList();return blocks;
}

export default function App(){
  const [messages,setMessages]=useState<Message[]>([]);
  const [input,setInput]=useState('');
  const [busy,setBusy]=useState(false);
  const [menu,setMenu]=useState(false);
  const [session,setSession]=useState('browser-session');
  const [chunks,setChunks]=useState<number|null>(null);
  const [provider,setProvider]=useState('unknown');
  const [crawlStatus,setCrawlStatus]=useState<CrawlStatus|null>(null);
  const picker=useRef<HTMLInputElement>(null);

  async function refreshHealth(){
    try{const response=await fetch('/health');const data=await response.json();setChunks(Number(data.chunks)||0);setProvider(String(data.provider||'unknown'))}
    catch{setChunks(null);setProvider('unknown')}
  }
  async function refreshCrawlStatus(){
    try{const response=await fetch('/api/scraper/status');if(response.ok)setCrawlStatus(await response.json())}
    catch{}
  }
  async function newChat(){
    try{
      const response=await fetch('/api/chat/new',{method:'POST'});const data=await response.json();
      setSession(data.session_id);localStorage.setItem('pccoe-chat-session',data.session_id);
    }catch{
      const id=crypto.randomUUID();setSession(id);localStorage.setItem('pccoe-chat-session',id);
    }
    setMessages([]);setMenu(false);
  }

  useEffect(()=>{
    let active=true;
    void refreshHealth();
    (async()=>{
      const saved=localStorage.getItem('pccoe-chat-session');
      if(saved){
        try{
          const response=await fetch(`/api/chat/${encodeURIComponent(saved)}`);
          if(response.ok){
            const data=await response.json();
            if(active){setSession(saved);setMessages((data.messages||[]).map((message:Message)=>({...message,sources:message.sources||[]})));return}
          }
        }catch{}
      }
      if(active)await newChat();
    })();
    return()=>{active=false};
  },[]);
  useEffect(()=>{
    void refreshCrawlStatus();
    const timer=window.setInterval(()=>void refreshCrawlStatus(),5000);
    return()=>window.clearInterval(timer);
  },[]);

  async function send(text=input){
    if(!text.trim()||busy)return;
    setMessages(current=>[...current,{role:'user',text}]);setInput('');setBusy(true);
    try{
      const response=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({message:text,session_id:session})});
      const data=await response.json();
      if(!response.ok)throw new Error(data.detail||'The assistant could not process that question.');
      setMessages(current=>[...current,{role:'assistant',text:data.answer||'I could not verify that from the available college sources. Try a more specific question.',sources:data.sources||[],fallback:Boolean(data.fallback),generation:data.generation}]);
    }catch(error){
      setMessages(current=>[...current,{role:'assistant',text:error instanceof Error?error.message:'I can’t reach the assistant service right now. Please try again shortly.',sources:[],fallback:true}]);
    }finally{setBusy(false)}
  }
  async function uploadFile(file?:File){
    if(!file)return;
    setBusy(true);
    try{
      const form=new FormData();form.append('file',file);
      const response=await fetch('/ingest',{method:'POST',body:form});const data=await response.json();
      if(!response.ok)throw new Error(data.detail||'Upload failed');
      setMessages(current=>[...current,{role:'assistant',text:`Added ${file.name} to the source library (${data.chunks_added} searchable chunks). Ask a question about it and the answer will link back to your document.`,sources:[],fallback:false}]);
      await refreshHealth();
    }catch(error){
      setMessages(current=>[...current,{role:'assistant',text:error instanceof Error?error.message:'Upload failed.',fallback:true}]);
    }finally{setBusy(false);if(picker.current)picker.current.value=''}
  }

  return <main className="shell">
    <header>
      <button className="icon quiet" onClick={()=>setMenu(!menu)} aria-label="Menu"><Menu size={18}/></button>
      <div className="brand"><div className="brandmark"><Sparkles size={17}/></div><div><strong>College Knowledge Assistant</strong><small>Official PCCOE information • Sources included</small></div></div>
      <a className="site-pill" href="https://www.pccoepune.com/" target="_blank" rel="noreferrer">PCCOE Pune <span>↗</span></a>
    </header>
    {menu&&<aside>
      <button onClick={()=>void newChat()}><Plus size={16}/> New chat</button>
      <button onClick={()=>{setMenu(false);picker.current?.click()}}><FileUp size={16}/> Add a document</button>
      <small className="crawl-status">Live cache: {crawlStatus?.cached_sources??0} source URLs</small>
      <small className="crawl-status">Public PCCOE pages are fetched when needed and cached temporarily in memory. Restarting clears the cache.</small>
    </aside>}
    <input ref={picker} type="file" accept=".pdf,.docx,.txt,.md" hidden onChange={event=>void uploadFile(event.target.files?.[0])}/>
    <section className="conversation">
      {messages.length===0?<div className="welcome">
        <div className="hero-icon"><Sparkles size={23}/></div>
        <h1>How can I help you?</h1>
        <p>Ask anything. I’ll use conversation context for general questions and search official PCCOE sources when you ask about college-specific facts.</p>
        {chunks===0&&<div className="empty-library">
          <strong>Your source library is empty</strong>
          <span>Ask a PCCOE question to fetch relevant public pages when needed, or import your own document.</span>
          <button onClick={()=>picker.current?.click()}><FileUp size={14}/> Add a document</button>
          <small>New live pages stay in a temporary memory cache; robots.txt and public-site limits are respected.</small>
        </div>}
        <div className="cards">{ideas.map(([title,desc,Icon])=><button className="suggestion" key={title} onClick={()=>send(title)}><span className="card-icon"><Icon size={16}/></span><strong>{title}</strong><small>{desc}</small></button>)}</div>
        <div className="trust"><ShieldCheck size={14}/>{chunks===null?'Connecting to the source library…':`${chunks} existing indexed chunks • Live pages cached temporarily`}</div>
      </div>:<div className="messages">
        {messages.map((message,index)=><article className={'message '+message.role} key={index}>
          <div className="avatar">{message.role==='assistant'?<Sparkles size={15}/>:<span>You</span>}</div>
          <div className="bubble">
            <div className="who">{message.role==='assistant'?(message.generation==='general-model'?'Assistant':'Assistant · PCCOE'):'You'}{message.role==='assistant'&&<span className={'verified '+(message.fallback?'unverified':'')}>{message.generation==='general-model'?'• General answer':message.fallback?'• Not verified':(message.sources?.length??0)>0?'• Sources linked':message.text.includes('?')?'• Follow-up question':'• Source library updated'}</span>}</div>
            {message.role==='assistant'?<div className="answer-text">{renderAnswer(message.text)}</div>:<p>{message.text}</p>}
            {(message.sources?.length??0)>0&&<div className="sources"><b>References</b>{message.sources?.map((source,index)=><a key={index} href={source.url} target="_blank" rel="noreferrer">{source.id?`${source.id} `:''}{source.title}{source.page?` · page ${source.page}`:''}<span>↗</span></a>)}</div>}
          </div>
        </article>)}
        {busy&&<div className="loading"><span/> Understanding your question and conversation context; checking official PCCOE sources when relevant…</div>}
      </div>}
    </section>
    <footer>
      <div className="composer">
        <textarea value={input} onChange={event=>setInput(event.target.value)} onKeyDown={event=>{if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();void send()}}} placeholder="Ask anything…" rows={1}/>
        <button className="send" disabled={!input.trim()||busy} onClick={()=>void send()} aria-label="Send"><ArrowUp size={18}/></button>
      </div>
      <p>{provider==='mock'?'General chat and multilingual replies need a configured Gemini, Groq, or Ollama provider. ':provider==='unknown'?'Ask anything; configure an AI provider for general chat. ':'Ask anything. PCCOE-specific facts should be checked against linked sources. '}AI can make mistakes.</p>
    </footer>
  </main>
}
