import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio
import os
from numpy import dot
from numpy.linalg import norm

def deleteDirectory():
    filelist = [ f for f in os.listdir('Outputs') if f.endswith(".png") ]
    for f in filelist:
        os.remove(os.path.join('Outputs', f))

def predict():
    deleteDirectory()
    gan_outputs=sio.loadmat("test_outputs/1_gan_outputs.mat")
    real_sig=sio.loadmat("test_outputs/1_real_sig.mat")
    gan_outputs=gan_outputs["gan_outputs"]
    real_sig=real_sig["real_sig"]
    ab_beats=sio.loadmat("mats/R1.mat")
    S=ab_beats["S"]
    V=ab_beats["V"]
    
    S = pd.DataFrame(data =S)
    V = pd.DataFrame(data =V)
    
    win_size=int(np.floor(len(gan_outputs)/4000))
    
    gan_outputs=gan_outputs[:win_size*4000]
  
    real_sig=real_sig[:win_size*4000]
    
    gan_outputs1=gan_outputs.reshape(win_size,4000)
   
    real_sig1=real_sig.reshape(win_size,4000)
    
    S_arr=np.zeros(((win_size*4000),1))
    V_arr=np.zeros(((win_size*4000),1))
    S_arr[S.values]=1
    V_arr[V.values]=1
    S_arr=S_arr.reshape(win_size,4000)
    V_arr=V_arr.reshape(win_size,4000)
    accuracy = 0
    for i in range(0,10):
        gan_outputs=gan_outputs1[i,:]
        real_sig=real_sig1[i,:]
        V=V_arr[i,:]
        S=S_arr[i,:]
        acc = dot(gan_outputs, real_sig)/(norm(gan_outputs) * norm(real_sig))
        accuracy = accuracy + acc
        print(str(acc))
        time_axis=np.arange(i*4000,(i+1)*4000)/400              
        a=plt.figure()
        a.set_size_inches(12, 10)
        ax=plt.subplot(211)
        major_ticksx = np.arange(10*i, 10*(i+1),1 )
        minor_ticksx = np.arange(10*i, 10*(i+1), 0.25)
        major_ticksy = np.arange(-1.5, 1.5,0.3 )
        minor_ticksy = np.arange(-1.5, 1.5, 0.075)            
        ax.set_xticks(major_ticksx)
        ax.set_xticks(minor_ticksx, minor=True)          
        ax.set_yticks(major_ticksy)
        ax.set_yticks(minor_ticksy, minor=True)
        
        plt.plot(time_axis,real_sig,linewidth=0.7,color='k')
        plt.scatter(time_axis[real_sig*S!=0], real_sig[real_sig*S!=0], c='#bcbd22',  s=100,marker=(5, 1), alpha=0.5)
        plt.scatter(time_axis[real_sig*V!=0],real_sig[real_sig*V!=0], c='#2ca02c',s=100, marker=(5, 1), alpha=0.5)     
        ax.grid(which='minor', alpha=0.2,color='r')
        ax.grid(which='major', alpha=0.5,color='r')           
        plt.title("Original ECG Segment", fontsize=15)
        plt.axis([10*i, 10*(i+1),-1.5, 1.5])
        plt.xlabel('Time (seconds)', fontsize=13)
        plt.ylabel('Amplitude', fontsize=13)
        ax2=plt.subplot(212, sharex = ax)
        # Major ticks every 20, minor ticks every 5
        major_ticksx = np.arange(10*i, 10*(i+1),1 )
        minor_ticksx = np.arange(10*i, 10*(i+1), 0.25)          
        major_ticksy = np.arange(-1.5, 1.5,0.3 )
        minor_ticksy = np.arange(-1.5, 1.5, 0.075)         
        ax2.set_xticks(major_ticksx)
        ax2.set_xticks(minor_ticksx, minor=True)         
        ax2.set_yticks(major_ticksy)
        ax2.set_yticks(minor_ticksy, minor=True)
        plt.plot(time_axis,gan_outputs,linewidth=0.7,color='k')
        plt.scatter(time_axis[gan_outputs*S!=0], gan_outputs[gan_outputs*S!=0], c='#bcbd22',  s=100,marker=(5, 1), alpha=0.5)
        plt.scatter(time_axis[gan_outputs*V!=0],gan_outputs[gan_outputs*V!=0], c='#2ca02c',s=100, marker=(5, 1), alpha=0.5)    
        ax2.grid(which='minor', alpha=0.2,color='r')
        ax2.grid(which='major', alpha=0.5,color='r')           
        plt.title("Operational Cycle-GAN", fontsize=15)
        plt.xlabel('Time (seconds)', fontsize=13)
        plt.ylabel('Amplitude', fontsize=13)
        plt.axis([10*i, 10*(i+1),-1.5, 1.5])         
        plt.tight_layout(pad=1.0)
        fname="Outputs/"+str(i)+".png"
        plt.savefig(fname,dpi=200)
        plt.close()
    accuracy = accuracy / 10
    print(accuracy)
predict()

