"""Fit and audit a preliminary empirical joint distribution on 2024 only."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    p=argparse.ArgumentParser(); p.add_argument('input'); p.add_argument('--output-dir',default='m5_possession_model_v2'); a=p.parse_args(); out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(a.input); assert df.duration.between(0,1200).all() and df.points.between(0,8).all(); assert (df.start_clock-df.end_clock==df.duration).all(); assert (df.offense_id!=df.defense_id).all()
    df['point_bin']=df.points.clip(upper=4); df['duration_bin']=np.minimum((df.duration.clip(lower=1)-1)//5,7); train=df[df.season==2024]; assert len(train)>0
    counts=np.zeros((5,8),dtype=int); np.add.at(counts,(train.point_bin.to_numpy(),train.duration_bin.to_numpy()),1); probs=(counts+.5)/(counts.sum()+20)
    labels=['0-5','6-10','11-15','16-20','21-25','26-30','31-35','36+']; pd.DataFrame(probs,index=['0','1','2','3','4+'],columns=labels).to_csv(out/'joint_probabilities.csv'); pd.DataFrame(counts,index=['0','1','2','3','4+'],columns=labels).to_csv(out/'joint_counts.csv')
    train[['points','duration']].value_counts().rename('count').reset_index().to_csv(out/'empirical_templates.csv',index=False)
    stats=df.groupby('season').agg(games=('game_id','nunique'),possessions=('points','size'),mean_points=('points','mean'),mean_duration=('duration','mean'),zero_point_fraction=('points',lambda x:(x==0).mean()),long_fraction=('duration',lambda x:(x>35).mean())); stats.to_csv(out/'season_diagnostics.csv'); print(stats.to_string()); print(pd.DataFrame(probs,columns=labels).to_string(index=False)); print('Training possessions:',len(train)); print('Saved',out)
    (out/'metadata.json').write_text(json.dumps({'training_season':2024,'training_games':int(train.game_id.nunique()),'training_possessions':len(train),'smoothing_per_cell':.5,'warning':'Preliminary selected intervals; ambiguous intervals excluded; zero durations retained. Not a validated full possession simulator.'},indent=2))
if __name__=='__main__': main()
