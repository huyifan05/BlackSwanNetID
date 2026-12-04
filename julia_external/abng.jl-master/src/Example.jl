using ABNG

Random.seed!(777)
tarNet=erdos_renyi(100,500)
actionSet=[action1,action2,action3,action4,action5,action6,action7,action8]

#add output directory and files for action matrix at the end
aM,sol_quality=extract_action_matrix(tarNet,actionSet,5,0.7,1/25,1)

#option to save data to file(s?)
cgraph=generate_action_graph(starting_network(tarNet,0.7),actionSet,aM',0.5)

#draw(PNG("target.png", 16cm, 16cm), gplot(tarNet))
#draw(PNG("test.png", 16cm, 16cm), gplot(cgraph))
