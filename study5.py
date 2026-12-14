"""English sentence length, lexical stress and grammatical category cues."""
arms = ['scratch','boundary','boundary_shuffle','stress','stress_shuffle','pos','pos_shuffle','clear']
contrasts = [(a,b) for a in ('boundary','stress','pos') for b in ('scratch',a+'_shuffle')]
contrasts.append(('clear','scratch'))
if __name__=='__main__':
    from train import run
    run(5,arms,contrasts)
