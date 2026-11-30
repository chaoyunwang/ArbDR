function [mean_ms,mean_ld, mean_ad,mean_aad] = evalScriptWarpdoc(gtdir, imdir, verbose)
% add LD path
% https://people.csail.mit.edu/celiu/SIFTflow/
% change the path to your SIFTflow folder
addpath(genpath('./SIFTflow'));

res = cell(170, 1);

for k = 0 : 169
    gt_name = sprintf('%s/%04d.jpg', gtdir, k);
    if ~isfile(gt_name)
        fprintf('%s - Not file (ref/input)\n', gt_name)
        res{k + 1} =[k, -1,-1,-1,-1];
        continue 
    end
    rimg = rgb2gray(imread(gt_name));
    t = zeros(5);
    de_name= sprintf('%s/%04d.png', imdir, k);
    if isfile(de_name)
        if verbose
            fprintf('Running %d ... ', k)
        end
        ximg = rgb2gray(imread(de_name));
        [rh,rw,~]=size(rimg);
        rimg=imresize(rimg,sqrt(598400/(rh*rw)),'bicubic');
        [rh,rw,~]=size(rimg);
        ximg=imresize(ximg,[rh rw],'bicubic');
        
        [vx, vy] = siftFlow(rimg, ximg);
        [ad] = evalAlignedUnwarp(rimg, vx, vy);

        [sd]= evalSd(rimg, vx, vy);

        [ms, ld] = evalUnwarp(ximg, rimg, vx, vy);

        t = [k,ms, ld,ad,sd];
    else
        t = [k, -1,-1,-1,-1];
        fprintf('%s - Not file\n', de_name)
    end

    res{k + 1} = t;
end
res = cell2mat(res);
valres = res(res(:, 3) > 0, :);
avg = mean(valres, 1);

mean_ms = avg(2);
mean_ld = avg(3);
mean_ad = avg(4);
mean_aad = avg(5);
res = cat(1, res, avg);

save(sprintf('%s/individual_res.txt', imdir), 'res', '-ascii');
end