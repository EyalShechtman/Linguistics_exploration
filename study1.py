"""Hebrew transfer and the contribution of within-sentence order."""
arms = ['scratch','he','he_shuffle']
contrasts = [('he','scratch'),('he','he_shuffle')]
if __name__=='__main__':
    from train import run
    run(1,arms,contrasts)
