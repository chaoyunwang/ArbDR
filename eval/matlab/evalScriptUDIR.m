function [mean_ms, mean_ld,mean_ad,mean_aad] = evalScriptUDIR(gtdir, imdir, verbose)
% add LD path
% https://people.csail.mit.edu/celiu/SIFTflow/
% change the path to your SIFTflow folder
addpath(genpath('./SIFTflow'));

res = cell(195, 1);
for k = 1 : 195
    if ~isfile(sprintf('%s/%d.png', gtdir, k))
        fprintf('%s - Not file (ref/input)\n', sprintf('%s/%d.png', gtdir, k))
        res{k} = [k, -1, -1, -1, -1];
        continue
    end
    rimg = rgb2gray(imread(sprintf('%s/%d.png', gtdir, k)));
    t = zeros(5);
    if isfile(sprintf('%s/%d.png', imdir, k))
        if verbose
            fprintf('Running %d ... ', k)
        end
        ximg = rgb2gray(imread(sprintf('%s/%d.png', imdir, k)));
        [rh,rw,~]=size(rimg);
        rimg=imresize(rimg,sqrt(598400/(rh*rw)),'bicubic');
        [rh,rw,~]=size(rimg);
        ximg=imresize(ximg,[rh rw],'bicubic');

        ref_msk = rimg;
        m1 = ximg == 0;
        ref_msk(m1) = 0;

        [ms,ld,vx,vy,val_mask] = evalUnwarp_UDIR(ximg,rimg,ref_msk);
        [ad] = evalAlignedUnwarp_withmask(ref_msk, vx, vy,val_mask);
        [aad]= evalSd_withmask(rimg,val_mask, vx, vy);

        t = [k,ms, ld,ad,aad];
    else
        t = [k, -1, -1,-1,-1];
        fprintf('%s - Not file\n', sprintf('%s/%d.png', imdir, k))
    end

    res{k} = t;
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