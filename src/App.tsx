import {useEffect,useRef,useState,type FormEvent,type ReactElement} from 'react';
import {ArrowUp,BookOpen,CalendarDays,GraduationCap,LogOut,MessageSquare,Plus,ShieldCheck,Sparkles,Trash2} from 'lucide-react';

type Source={id?:string;title:string;url:string;page?:number;category?:string;type?:string};
type Message={role:'user'|'assistant';text:string;sources?:Source[];fallback?:boolean;generation?:string};
type Chat={session_id:string;title:string;updated_at:string;preview?:string|null};
type User={id:number;email:string};
const ideas=[['Admission process','Eligibility criteria, entrance exams & required documents',GraduationCap],['Find my syllabus','Course structure, modules, exams & resources',BookOpen],['Exam timetable','Dates, schedules, notices & exam guidelines',CalendarDays],['Fee structure','Annual tuition fees, category-wise details',ShieldCheck]] as const;

function apiFetch(input:RequestInfo|URL,init:RequestInit={}){
  return fetch(input,{...init,credentials:'include'});
}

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
  const lines=text.split(/\r?\n/);
  for(let index=0;index<lines.length;index++){
    const value=lines[index].trim();
    if(!value){flushList();continue;}
    if(value.startsWith('|')&&index+1<lines.length&&/^\s*\|?[\s:|-]+\|?\s*$/.test(lines[index+1])){
      flushList();
      const rows:string[][]=[value.split('|').slice(1,-1).map(cell=>cell.trim())];
      index+=2;
      while(index<lines.length&&lines[index].trim().startsWith('|')){
        rows.push(lines[index].trim().split('|').slice(1,-1).map(cell=>cell.trim()));index++;
      }
      index--;
      blocks.push(<div className="table-scroll" key={`table-${index}`}><table className="answer-table"><thead><tr>{rows[0].map((cell,column)=><th key={column}>{renderInline(cell)}</th>)}</tr></thead><tbody>{rows.slice(1).map((row,rowIndex)=><tr key={rowIndex}>{rows[0].map((_,column)=><td key={column}>{renderInline(row[column]||'')}</td>)}</tr>)}</tbody></table></div>);
      continue;
    }
    const bullet=value.match(/^[-*•]\s+(.+)/);const numbered=value.match(/^\d+[.)]\s+(.+)/);
    if(bullet||numbered){const nextType=bullet?'ul':'ol';if(listType&&listType!==nextType)flushList();listType=nextType;listItems.push(<li key={`item-${index}`}>{renderInline((bullet||numbered)![1])}</li>);continue;}
    flushList();
    const heading=value.match(/^(#{1,3})\s+(.+)/);
    if(heading){blocks.push(<h3 className="answer-heading" key={index}>{renderInline(heading[2])}</h3>);continue;}
    blocks.push(<p key={index}>{renderInline(value)}</p>);
  }
  flushList();return blocks;
}

export default function App(){
  const [user,setUser]=useState<User|null>(null);
  const [authMode,setAuthMode]=useState<'login'|'register'>('login');
  const [email,setEmail]=useState('');
  const [password,setPassword]=useState('');
  const [authError,setAuthError]=useState('');
  const [authBusy,setAuthBusy]=useState(false);
  const [initializing,setInitializing]=useState(true);
  const [messages,setMessages]=useState<Message[]>([]);
  const [input,setInput]=useState('');
  const [busy,setBusy]=useState(false);
  const [sidebarOpen,setSidebarOpen]=useState(false);
  const [session,setSession]=useState('');
  const [chats,setChats]=useState<Chat[]>([]);
  const [provider,setProvider]=useState('unknown');
  const picker=useRef<HTMLTextAreaElement>(null);

  async function fetchChats(){
    const response=await apiFetch('/api/chats');
    if(response.status===401){setUser(null);setSession('');setMessages([]);throw new Error('Your session expired. Please sign in again.')}
    const data=await response.json();
    if(!response.ok)throw new Error(data.detail||'Could not load chat history.');
    const items=(data.items||[]) as Chat[];setChats(items);return items;
  }
  async function openChat(id:string){
    const response=await apiFetch(`/api/chat/${encodeURIComponent(id)}`);
    const data=await response.json();
    if(response.status===401){setUser(null);setSession('');setMessages([]);throw new Error('Your session expired. Please sign in again.')}
    if(!response.ok)throw new Error(data.detail||'Could not open this chat.');
    setSession(id);setMessages((data.messages||[]).map((message:Message)=>({...message,sources:message.sources||[]})));setSidebarOpen(false);
  }
  async function createChat(){
    const response=await apiFetch('/api/chat/new',{method:'POST'});
    const data=await response.json();
    if(response.status===401){setUser(null);throw new Error('Your session expired. Please sign in again.')}
    if(!response.ok)throw new Error(data.detail||'Could not create a new chat.');
    const id=String(data.session_id);setSession(id);setMessages([]);setSidebarOpen(false);
    await fetchChats();return id;
  }
  async function restoreChats(){
    const items=await fetchChats();
    if(items.length)await openChat(items[0].session_id);
    else await createChat();
  }

  useEffect(()=>{
    let active=true;
    (async()=>{
      try{
        const response=await apiFetch('/api/auth/me');
        if(!response.ok)return;
        const data=await response.json();
        if(!active)return;
        setUser(data.user);setProvider('live');
        await restoreChats();
      }catch(error){if(active&&error instanceof Error)setAuthError(error.message)}
      finally{if(active)setInitializing(false)}
    })();
    return()=>{active=false};
  },[]);

  async function submitAuth(event:FormEvent<HTMLFormElement>){
    event.preventDefault();setAuthBusy(true);setAuthError('');
    try{
      const response=await apiFetch(`/api/auth/${authMode==='register'?'register':'login'}`,{
        method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({email,password}),
      });
      const data=await response.json();
      if(!response.ok)throw new Error(data.detail||'Could not sign in.');
      setUser(data.user);setPassword('');setProvider('live');await restoreChats();
    }catch(error){setAuthError(error instanceof Error?error.message:'Could not sign in. Please try again.')}
    finally{setAuthBusy(false)}
  }
  async function signOut(){
    await apiFetch('/api/auth/logout',{method:'POST'}).catch(()=>undefined);
    setUser(null);setSession('');setChats([]);setMessages([]);setInput('');setSidebarOpen(false);
  }
  async function removeChat(id:string){
    try{
      const response=await apiFetch(`/api/chat/${encodeURIComponent(id)}`,{method:'DELETE'});
      if(!response.ok)throw new Error('Could not delete this chat.');
      const remaining=await fetchChats();
      if(session===id){
        if(remaining.length)await openChat(remaining[0].session_id);
        else await createChat();
      }
    }catch(error){setAuthError(error instanceof Error?error.message:'Could not delete this chat.')}
  }
  async function send(text=input){
    if(!text.trim()||busy||!session)return;
    const question=text.trim();setMessages(current=>[...current,{role:'user',text:question}]);setInput('');setBusy(true);setAuthError('');
    try{
      const response=await apiFetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({message:question,session_id:session})});
      const data=await response.json();
      if(response.status===401){setUser(null);setSession('');setMessages([]);throw new Error('Your session expired. Please sign in again.')}
      if(!response.ok)throw new Error(data.detail||'The assistant could not process that question.');
      setMessages(current=>[...current,{role:'assistant',text:data.answer||'I could not verify that from the available official sources. Try a more specific question.',sources:data.sources||[],fallback:Boolean(data.fallback),generation:data.generation}]);
      await fetchChats();
    }catch(error){
      setMessages(current=>[...current,{role:'assistant',text:error instanceof Error?error.message:'I can’t reach the assistant service right now. Please try again shortly.',sources:[],fallback:true}]);
    }finally{setBusy(false)}
  }

  if(initializing)return <main className="auth-page"><div className="auth-card"><div className="hero-icon"><Sparkles size={23}/></div><p>Connecting securely…</p></div></main>;
  if(!user)return <main className="auth-page"><form className="auth-card" onSubmit={submitAuth}>
    <div className="hero-icon"><Sparkles size={23}/></div><h1>{authMode==='login'?'Welcome back':'Create your account'}</h1>
    <p>Your account keeps your chats private and available when you return.</p>
    <label>Email address<input type="email" autoComplete="email" required maxLength={254} value={email} onChange={event=>setEmail(event.target.value)} placeholder="you@example.com"/></label>
    <label>Password<input type="password" autoComplete={authMode==='login'?'current-password':'new-password'} required minLength={authMode==='register'?12:1} maxLength={128} value={password} onChange={event=>setPassword(event.target.value)} placeholder={authMode==='register'?'At least 12 characters':'Your password'}/></label>
    {authError&&<div className="auth-error" role="alert">{authError}</div>}
    <button className="auth-submit" disabled={authBusy}>{authBusy?'Please wait…':authMode==='login'?'Sign in':'Create account'}</button>
    <button type="button" className="auth-switch" onClick={()=>{setAuthError('');setAuthMode(authMode==='login'?'register':'login')}}>{authMode==='login'?'New here? Create an account':'Already have an account? Sign in'}</button>
    <small>Passwords are securely hashed. Chat history is private to your account.</small>
  </form></main>;

  return <main className="shell">
    {sidebarOpen&&<button className="sidebar-backdrop" aria-label="Close chat history" onClick={()=>setSidebarOpen(false)}/>}
    <aside className={`chat-sidebar ${sidebarOpen?'open':''}`}>
      <div className="sidebar-heading"><strong>Your chats</strong><button className="icon" onClick={()=>setSidebarOpen(false)} aria-label="Close chat history">×</button></div>
      <button className="new-chat" onClick={()=>void createChat()}><Plus size={16}/> New chat</button>
      <nav className="chat-list" aria-label="Chat history">{chats.map(chat=><div className={`chat-row ${session===chat.session_id?'selected':''}`} key={chat.session_id}>
        <button className="chat-select" onClick={()=>void openChat(chat.session_id)}><MessageSquare size={15}/><span>{chat.title||chat.preview||'New chat'}</span></button>
        <button className="chat-delete" onClick={()=>void removeChat(chat.session_id)} aria-label={`Delete ${chat.title||'chat'}`}><Trash2 size={14}/></button>
      </div>)}</nav>
      <div className="sidebar-account"><span title={user.email}>{user.email}</span><button onClick={()=>void signOut()}><LogOut size={15}/> Sign out</button></div>
    </aside>
    <header>
      <button className="icon quiet" onClick={()=>setSidebarOpen(true)} aria-label="Open chat history"><MessageSquare size={18}/></button>
      <div className="brand"><div className="brandmark"><Sparkles size={17}/></div><div><strong>College Knowledge Assistant</strong><small>Live official PCCOE sources • Source links included</small></div></div>
      <a className="site-pill" href="https://www.pccoepune.com/" target="_blank" rel="noreferrer">PCCOE Pune <span>↗</span></a>
    </header>
    {authError&&<div className="app-alert" role="alert">{authError}<button onClick={()=>setAuthError('')} aria-label="Dismiss error">×</button></div>}
    <section className="conversation">
      {messages.length===0?<div className="welcome">
        <div className="hero-icon"><Sparkles size={23}/></div>
        <h1>How can I help you?</h1>
        <p>Ask a question about PCCOE or start a general conversation. PCCOE facts are checked against live official pages when you ask.</p>
        <div className="cards">{ideas.map(([title,desc,Icon])=><button className="suggestion" key={title} onClick={()=>void send(title)}><span className="card-icon"><Icon size={16}/></span><strong>{title}</strong><small>{desc}</small></button>)}</div>
        <div className="trust"><ShieldCheck size={14}/>Official pages are fetched when needed; source content isn’t added to a persistent index.</div>
      </div>:<div className="messages">
        {messages.map((message,index)=><article className={'message '+message.role} key={index}>
          <div className="avatar">{message.role==='assistant'?<Sparkles size={15}/>:<span>You</span>}</div>
          <div className="bubble">
            <div className="who">{message.role==='assistant'?(message.generation==='general-model'?'Assistant':'Assistant · PCCOE'):'You'}{message.role==='assistant'&&<span className={'verified '+(message.fallback?'unverified':'')}>{message.generation==='general-model'?'• General answer':message.fallback?'• Not verified':(message.sources?.length??0)>0?'• Sources linked':message.text.includes('?')?'• Follow-up question':'• Ready'}</span>}</div>
            {message.role==='assistant'?<div className="answer-text">{renderAnswer(message.text)}</div>:<p>{message.text}</p>}
            {(message.sources?.length??0)>0&&<div className="sources"><b>Official sources</b>{message.sources?.map((source,index)=><a key={index} href={source.url} target="_blank" rel="noreferrer">{source.id?`${source.id} `:''}{source.title}{source.page?` · page ${source.page}`:''}<span>↗</span></a>)}</div>}
          </div>
        </article>)}
        {busy&&<div className="loading"><span/> Checking your question and fetching current PCCOE sources…</div>}
      </div>}
    </section>
    <footer>
      <div className="composer">
        <textarea ref={picker} value={input} onChange={event=>setInput(event.target.value)} onKeyDown={event=>{if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();void send()}}} placeholder="Ask anything…" rows={1}/>
        <button className="send" disabled={!input.trim()||busy} onClick={()=>void send()} aria-label="Send"><ArrowUp size={18}/></button>
      </div>
      <p>{provider==='unknown'?'PCCOE answers are grounded in official pages when available. ':'PCCOE pages are checked live; chats are saved to your account. '}AI can make mistakes.</p>
    </footer>
  </main>;
}
