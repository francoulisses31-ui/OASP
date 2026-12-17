import { pipeline, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.2';
env.allowLocalModels=false;
env.backends.onnx.wasm.numThreads=1;
let model;
self.onmessage=async ({data})=>{try{
 if(!model)model=await pipeline('automatic-speech-recognition','onnx-community/whisper-tiny',{device:'wasm',dtype:'q8',progress_callback:p=>{if(p.status==='progress')self.postMessage({type:'progress',text:'Baixando modelo: '+(p.file||'')+' '+Math.round(p.progress||0)+'%'});}});
 self.postMessage({type:'progress',text:'Reconhecendo áudio. Mantenha o aplicativo aberto…'});
 const opts={chunk_length_s:30,stride_length_s:5,task:'transcribe',return_timestamps:true};if(data.language)opts.language=data.language;
 const result=await model(data.samples,opts);
 self.postMessage({type:'result',text:result.text||''});
}catch(e){self.postMessage({type:'error',text:e.message||String(e)});}};
