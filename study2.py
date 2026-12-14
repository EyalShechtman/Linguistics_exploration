"""Natural language comparisons and controlled agreement manipulations."""
arms = ['scratch','he','tr','fr','rich','broken','flat']
contrasts = [('rich','broken'),('rich','flat'),('he','fr'),('tr','fr'),('tr','he')]
if __name__=='__main__':
    from train import run
    run(2,arms,contrasts)
