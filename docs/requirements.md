# Requirements

Three clients, three MOOT data sets, one shared codebase.
Each ask is in the client's words and tagged with the skill it demos.

## Domain: Marketing

**Data:** MOOT `optimize/sales_data/Marketing_Analytics.csv`
**Client:** Sam, marketing manager of a grocery and wine retailer. He wants to spend a limited mail and phone budget on the customers who will actually buy, respond and stay.

| # | Sam's ask | Skill |
|--:|---|---|
| 1 | Who are our best customers: loyal, buying often, never complaining? | remember |
| 2 | Group our customers into a handful of types I can name and plan for. | remember |
| 3 | Before we spend money calling this customer, guess whether they will say yes to the next campaign. | guess |
| 4 | For a new sign-up, guess how often they will shop with us in store, online and by catalog. | guess |
| 5 | Do families with teenagers really shop differently? | certify |
| 6 | Do our big wine buyers really respond to campaigns more than everyone else? | certify |
| 7 | Each time a new customer signs up, tell me whether to send them a discount coupon. | flow |
| 8 | Tell me when you've seen enough new sign-ups that your advice stops changing. | flow |
| 9 | What do the customers who ignored our last campaign have in common? | blame |
| 10 | Why do some people visit the website a lot but hardly ever buy? | blame |
| 11 | When you say a customer is not worth contacting, explain why in plain words. | justify |
| 12 | When you recommend contacting a customer, show me similar customers and whether they responded. | justify |
| 13 | Find the customers most likely to respond, while looking up as few past responses as possible. | choose |
| 14 | For our new family campaign, find the customers with kids at home who are most likely to respond. | choose |
| 15 | These customers haven't bought anything in over two months. What is the smallest difference between them and similar customers who still respond to us? | fix |
| 16 | These customers mostly buy on discount. What is the smallest difference between them and similar customers who mostly pay full price? | fix |
| 17 | Spot customer records that are probably typos, such as strange incomes or negative spending. | spot |
| 18 | Which customers spend far more, or far less, than people with similar income and family? | spot |
| 19 | We could just contact our richest customers. Is your advice any better than that? | race |
| 20 | Right now we contact the customers who spent the most and said yes to the most past campaigns. Does your advice find more responders than that? | race |

## Domain: Telco

**Data:** MOOT `optimize/financial_data/WA_Fn-UseC_-Telco-Customer-Churn.csv`
**Client:** John, an executive at a regional phone and telecom provider, looking into ways to reduce customer churn on a limited budget.

| # | John's ask | Skill |
|--:|---|---|
| 1 | Which groups have the highest churn rates right now? | remember |
| 2 | I am considering an offer giving senior citizens a free additional phone line. How much would that improve their churn rate? | fix |
| 3 | What do fiber customers that churn tend to have in common? | blame |
| 4 | What does a typical loyal customer look like in terms of contract, tenure, and services? | remember |
| 5 | If I give month-to-month customers in their first year a free tech support add-on, how much would their churn drop? | fix |
| 6 | Controlling for all other variables, does payment method influence churn? | blame |
| 7 | Which customers pay the highest monthly bills, and what services are they on? | remember |
| 8 | I want to offer a discount to move month-to-month customers onto one-year contracts. Which segments would see the biggest drop in churn? | fix |
| 9 | Some customers that have been with us for several years still end up leaving. What separates them from customers that stay with us even longer? | blame |
| 10 | Does paperless billing increase churn risk among high-risk demographics? | blame |
| 11 | How does churn risk differ among customers with partners and dependents? | remember |
| 12 | Are customers with more lines less likely to switch? | remember |
| 13 | Monthly costs can vary, even among customers receiving the same services. How much does that affect churn? | blame |
| 14 | Which customers pay little and almost never leave (lowest priority for promotions)? | remember |
| 15 | Conversely, which customers pay the most and are the most at risk to leave? | remember |
| 16 | Do streaming add-ons improve retention? Or does the increase in the total bill turn customers away? | blame |
| 17 | Which single fact about a customer tells us the most about their likelihood of leaving? | blame |
| 18 | We offer several types of internet service. Does receiving faster internet service (e.g. fiber) reduce churn? | blame |
| 19 | I have authorization to give a 10% monthly discount to one demographic of customers. Help me maximize the benefit of this discount. | choose |
| 20 | Here's a new user. How likely are they to leave in the next year? | guess |

> Telco's asks cover five skills (remember, guess, blame, choose, fix). For the experiment its 20 asks are paired in skill order into 10 steps, like the other domains.

## Domain: NASA93

**Data:** MOOT `optimize/process/nasa93dem.csv`
**Client:** Morgan, head of cost estimation at a space-software program office, who signs off the budget for every new flight and ground software project, and takes the blame when one runs over in staff-months or ships full of bugs.

| # | Morgan's ask | Skill |
|--:|---|---|
| 1 | Which of our 93 past projects delivered the most software for the least effort and fewest bugs? | remember |
| 2 | Group our past projects into a handful of types I can name and budget for differently. | remember |
| 3 | A new project has just been proposed. How many staff-months should I budget for it? | guess |
| 4 | How many defects should QA expect from that project, so I know how many testers to assign? | guess |
| 5 | Do projects staffed with our top-rated analysts really need less effort, or is that just noise? | certify |
| 6 | Does squeezing a project's schedule really produce buggier software, or is that just folklore? | certify |
| 7 | As each new proposal arrives, tell me right away whether to approve, question, or reject it. | flow |
| 8 | Tell me when you've seen enough past projects that your estimates stop changing. | flow |
| 9 | What do our most over-budget projects have in common that the on-budget ones don't? | blame |
| 10 | Why do some projects ship far more bugs per thousand lines than others? | blame |
| 11 | When you say a project will be expensive, explain why in plain words my director will accept. | justify |
| 12 | When you recommend rejecting a proposal, show me the most similar past projects and how they turned out. | justify |
| 13 | Find the team and process setup with the best results, while digging up as few old project files as possible. | choose |
| 14 | For a new flight project where failure is not an option, which setup gives the fewest defects without blowing the budget? | choose |
| 15 | This proposal looks set to run over budget. What is the smallest change that would bring it in line? | fix |
| 16 | One team keeps shipping buggy code. What is the cheapest change that would make them look like our best teams? | fix |
| 17 | Flag records that are probably typos, like a tiny project logging thousands of staff-months. | spot |
| 18 | Which projects used far more, or far less, effort than similar projects? | spot |
| 19 | We estimate effort from code size alone. Does your estimate beat that rule of thumb? | race |
| 20 | Is your advice any better than just staffing every project with our top-rated people? | race |
