function [cool, hot, elec,storge_elec,storge_hot,climb ] = different_cons(t,x_best)
t=t+1;
M = 4;     %目标函数的数量
V =19;    %维数
individual_number=1000;
% cool=cell(individual_number,1);
% hot=cell(individual_number,1);
% elec=cell(individual_number,1);
% storge_elec=cell(individual_number,1);
% storge_hot=cell(individual_number,1);
cool=[];
hot=[];
elec=[];
storge_elec=[];
storge_hot=[];
climb=[];
s1=0;s2=0;s3=0;s4=0;s5=0;s6=0;
Kchpc=0.33;
Kchph=0.57;
Ktrans=1;
Kgb=0.9;
v=0.5;
Ce=10*[0.01 0.01 0.01 0.02 0.02   0.02 0.04 0.06 0.06 0.06   0.10 0.10 0.10 0.10 0.06   0.04 0.04 0.04 0.04 0.04   0.04 0.02 0.01 0.01];
Cg=[0.25 0.25 0.25 0.25 0.25   0.25 0.25 0.25 0.25 0.25   0.25 0.25 0.25 0.25 0.25   0.25 0.25 0.25 0.25 0.25   0.25 0.25 0.25 0.25 ];
Ces=10*[0.02 0.02 0.02 0.02 0.02 0.02 0.02 0.02 0.02 0.02 0.02 0.02 0.02 0.02 0.02 0.02 0.02 0.02 0.02 0.02 0.02 0.02 0.02 0.02 ];
Cts=10*[0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01];
Pw=[120 110 120 100 110  100 65 45 55 60   50 45 55 35 35  35 30 35 35 65  75 85 200 200];
Ppv=[0	0 0	0 0	     0 0 140 124 150     178 180 190 205 200    188	178	150	124	140	  120	0	0	0];
Lh=[450 440 430 430 440   450 470 480 490 490   490 480 470 460 450   460 470 460 450 480   480 470 470 470];
Le=[210 214 243 195 185   175 185 288 290 345   355 345 345 325 325   325 325 370 370 410    410 350 350 350];

La=[135 168 175 180 150   150 145 140 140 135   145 155 155 155 160   160 130 150 150 120   120 150 150 150];
Pre1=[10 6 7 5 5   5 15 12 30 35   45 55 55 55 55   55 50 50 50 50   50 30 30 30];         
Lh11=[
   0 0 0 0 0 0 0 0 35 45 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
   0 0 0 0 0 0 0 0 0 35 45 0 0 0 0 0 0 0 0 0 0 0 0 0;
   0 0 0 0 0 0 0 0 0 0 35 45 0 0 0 0 0 0 0 0 0 0 0 0];

Xesst=0.98;%电储能静态能量效率
Xescs=0.95;%电储能充电能量效率
Xesdcs=0.95;%电储能放电能量效率
Xtsst=0.95;%热储能静态能量效率
Xtscs=0.9;%热储能充电能量效率
Xtsdcs=0.9;%热储能放电能量效率
Xlsst=0.92;%热储能静态能量效率
Xlscs=0.9;%热储能充电能量效率
Xlsdcs=0.9;%热储能放电能量效率
v1=3.0;v2=2.9;v3=2.95;v4=3.1;w1=0.65;w2=0.7;

%设置每个维度值取值范围
 min_range = zeros(1, V); %创建数值为0的1*V数组
 max_range = ones(1,V);%创建数值为1的数组
%不同维度变量的取值最小值和最大值设置
 for i=1:19
       if i==1 %外部电网购电功率上下限 Pe
    min_range(i)= 0; % lower bound of vars
    max_range(i)=800; % upper bound of vars
       end
        if i==2  %燃气发电机的输出功率上下限 Pg1   
    min_range(i)= 200; % lower bound of vars
    max_range(i)=350; % upper bound of vars
        end
          if i==3   %蓄电池容量  Ees
   min_range(i)=20; % lower bound of vars
   max_range(i)=100; % upper bound of vars
          end     
          if i==4   %储热设备容量  Ets
    min_range(i)=20; % low20，0er bound of vars
    max_range(i)=80; % upper bound of vars
          end
             if i==5  %风力实际出力   Pw1
    min_range(i)= 0; % lower bound of vars
    max_range(i)=Pw(t); % upper bound of vars
             end
             if i==6  %光伏实际出力  Ppv1
    min_range(i)= 0; % lower bound of vars
    max_range(i)= Ppv(t); % upper bound of vars
             end
            if i==7  %蓄电池放电功率  Pesdc
    min_range(i)=0; % lower bound of vars
    max_range(i)=30; % upper bound of vars
            end
            if i==8  %蓄电池充电功率   Pesc
    min_range(i)=0; % lower bound of vars
    max_range(i)=30; % upper bound of vars
            end
            if i==9  %储热设备放热功率  Ptsdc
    min_range(i)=0; % lower bound of vars
    max_range(i)=30; % upper bound of vars
            end
            if i==10 %储热设备储热功率  Ptsc
    min_range(i)=0; % lower bound of vars
    max_range(i)=30; % upper bound of vars
            end
            if i==11 %电制冷机功率 Php
    min_range(i)= 0; % lower bound of vars
    max_range(i)=200; % upper bound of vars
            end
            if i==12  %吸收式制冷机功率  Hac
    min_range(i)= 0; % lower bound of vars
    max_range(i)=200; % upper bound of vars
            end
           if i==13  %乏风装置实际出力 Pfw
    min_range(i)=30; % lower bound of vars
    max_range(i)=150; % upper bound of vars
           end 
            if i==14 %气源实际出力  Pgb
    min_range(i)=30; % lower bound of vars
    max_range(i)=100; % upper bound of vars
            end
         
             if i==15  %水源热泵实际出力  Psb
    min_range(i)=30; % lower bound of vars
    max_range(i)=80; % upper bound of vars
             end    
             if i==16  %地源热泵实际出力  Pdb
    min_range(i)=30; % lower bound of vars
    max_range(i)=80; % upper bound of vars
             end     
           if i==17  %保存蓄电池充放电状态  uu
    min_range(i)=-0.5; % lower bound of vars
    max_range(i)=2.5; % upper bound of vars
           end       
           if i==18 %保存储热设备储放热状态  ut
    min_range(i)=-0.5; % lower bound of vars
    max_range(i)=2.5; % upper bound of vars
           end   
           if i==19   %表征是否调用可削减符合，决策变量   yct
    min_range(i)=0; % lower bound of vars
    max_range(i)=1; % upper bound of vars
           end   

 end
 while s1<=2000 ||s2<=2000 || s3<=2000 || s4<=2000 || s5<=2000||s6<=2000
% 生成个体
    for j = 1 : V
        %随机初始化种群
        x(j) = min_range(j) + (max_range(j) - min_range(j))*rand(1);%rand(n)返回一个n*n的数值在0到1之间的随机数矩阵                                        
    end   
 Pe=x(1);%向外部电网购电功率
Pg1=x(2);%燃气发电机的输出功率
Ees=x(3);%蓄电池容量
Ets=x(4);%储热设备容量
Pw1=x(5);%风力实际出力
Ppv1=x(6);%光伏实际出力
Pesdc=x(7);%蓄电池放电功率
Pesc=x(8);%蓄电池充电功率
Ptsdc=x(9);%储热设备放热功率
Ptsc=x(10);%储热设备储热功率
Php=x(11);%电制冷机功率
Hac=x(12);%吸收式制冷机功率
Pfw=x(13);%乏风装置实际出力
Pgb=x(14);%气源实际出力
Psb=x(15);%水源热泵实际出力
Pdb=x(16);%地源热泵实际出力  
uu=round(x(17));%round四舍五入取最近的整数或小数 %保存蓄电池充放电状态
ut=round(x(18));%保存储热设备储放热状态   
yct=round(x(19));%表征是否调用可削减符合，决策变量    
    
%%%%%%%%%%%%%%%约束
%%%冷热电
%确定蓄电池和储热设备的充放电状态
if uu==0%稳态
             u1=0;  %u1:蓄电池充电状态
             u2=0;  %u2:蓄电池放电状态 
 elseif uu==1
                u1=0;
                u2=1; 
 else
                  u1=1;  
                  u2=0; 
  end
  if ut==0
            u3=0;  %u3:t时刻储热状态
            u4=0;  %u4:t时刻放热状态
  elseif ut==1
                  u3=0;  
                  u4=1; 
  else
                   u3=1;  
                   u4=0; 
  end

dp1=Pe+Kchph*Pg1+Ppv1+Pw1-Php-u1*Pesc+u2*Pesdc-(Le(t)+Pfw+Pgb+Psb+Pdb); 
    %+Pre11(t)); 
    %上级电网+燃气轮机发电部分+光伏+风力-电制冷负荷-蓄电池充电+蓄电池放电-（原始电负荷+乏风实际出力+气源+水源+地源+柔性负荷）
dp2=Kchpc*Pg1+v1*Pfw+v2*Pgb+v3*Psb+v4*Pdb-Hac-u3*Ptsc+u4*Ptsdc-Lh(t);
    %燃气轮机发热+乏风+气源+水源+地源-吸热制冷-储热+放热-原始热负荷
dp3=w1*Php+w2*Hac-La(t);
    %电制冷功率+吸热制冷功率-原始冷负荷
if dp1>=0%电力输出大于等于用户需求与正常消耗
        m1=0;
else%电力输出小于用户需求与正常消耗，m1(t)保存t时刻的电力不足量
        m1=abs(dp1);
        %+Pre11(t))); 
end
if dp2>=0%热输出大于等于用户热需求
        m2=0;
else%热输出小于用户热需求，m2(t)保存t时刻热供应不足量
        m2=abs( dp2);
end%冷供应与用户冷需求
if dp3>=0%冷输出大于等于用户冷需求
        m3=0;
else%冷输出小于用户冷需求,m3(t)保存t时刻冷供应不足量
        m3=abs(dp3);
end
%%爬坡约束
if t>=2
    m4=max(0,abs(Pg1-x_best(2))-20);  % x2_best选择折衷解
end  
%电储能约束
     %计算t时刻蓄电池和储热设备的容量       
if t==1
      Ees=80*Xesst+u1*Pesc*Xescs-u2*Pesdc/Xesdcs; %t时刻蓄电池储能荷电状态
      Ets=50*Xtsst+u3*Ptsc*Xtscs-u4*Ptsdc/Xtsdcs; %t时刻储热设备容量
else

      Ees=Ees_t-1*Xesst+u1*Pesc*Xescs-u2*Pesdc/Xesdcs;%t时刻蓄电池储能更新
      Ets=Ets_t-1*Xtsst+u3*Ptsc*Xtscs-u4*Ptsdc/Xtsdcs;%t时刻储热设备容量更新  
end   
x(3)=Ees;%蓄电池容量
x(4)=Ets;%储热设备容量
% 储能约束
if Ees<20
    m5=20-Ees;
elseif Ees>100
    m5=Ees-100;
else
    m5=0;
end
% 储热约束
if Ets<20
    m6=20-Ets;
elseif Ets>80
    m6=Ets-80;
else
    m6=0;
end
%%% 存储结果
if m1==0   %供电平衡
    elec=[elec;x];
    s1=s1+1;
end
if m2==0   % 供热平衡
    hot=[hot;x];
    s2=s2+1;
end
if m3==0  % 供冷平衡
    cool=[cool;x];
    s3=s3+1;
end
if m5==0
    storge_elec=[storge_elec;x];
    s4=s4+1;
end
if m6==0
    storge_hot=[storge_hot;x];
    s5=s5+1;
end
if t==1
    climb=[];
    s6=s6+1;
else
    if m4==0
        climb=[climb;x];
        s6=s6+1;
    end
end
 end
end

%   save('D:\FL\GAN\DATA\elec_blance.mat','elec')
%  save('D:\FL\GAN\DATA\hot_blance.mat','hot')
%   save('D:\FL\GAN\DATA\cool_blance.mat','cool')   
%  save('D:\FL\GAN\DATA\storge_elec.mat','storge_elec')   
%  save('D:\FL\GAN\DATA\storge_hot.mat','storge_hot')   
    
    